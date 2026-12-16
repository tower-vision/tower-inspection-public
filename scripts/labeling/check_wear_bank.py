"""Verifica los JPEG de V5 contra Train antes de sustituir el manifiesto activo."""

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2

from scripts.labeling.wear_audit import inspect, summary
from scripts.labeling.wear_bank import (
    CACHE,
    CENTER_SYNTHETIC_METADATA,
    MASKS,
    RAW,
    ROOT,
    load,
    load_structure_mask,
    plan,
    prepare_mask,
    storage,
    training_rows,
)
from scripts.pipelines.center_detection.run import image_key, synthetic_rows
from src.preprocessing.center_detection.split import load_center_regions


def check_group(items):
    row, records = items
    photo = load(row)
    mask, state = prepare_mask(
        load_structure_mask(RAW / row["file_name"], MASKS, row["tower_id"]),
        photo.shape[:2],
    )
    assert state == "ok"
    results = {}
    for v in records:
        path = ROOT / v["file_name"]
        result = inspect((v, row, path), (photo, mask))
        assert result["pairs"] == 0 and 1 <= result["marks"] <= 20
        assert all(f["weak"] == 0 for f in result["features"])
        results[v["file_name"]] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Ejecutá sin -O")
    cv2.setNumThreads(1)
    rows = json.loads((CACHE / "sources.json").read_text())
    train = {image_key(r): r for r in rows}
    expected = Counter(r["file_name"] for _, _, r in plan(rows))
    results = {}
    done = set()
    staged = CACHE / "staged.jsonl"
    with ThreadPoolExecutor(2) as pool:
        while len(done) < len(rows):
            by_photo = defaultdict(list)
            for f in (CACHE / "rows").glob("*.json"):
                v = json.loads(f.read_text())
                by_photo[v["source_file_name"]].append(v)
            batch = [
                (r, by_photo[k])
                for r in rows
                if (k := r["file_name"]) not in done and len(by_photo[k]) == expected[k]
            ]
            if not batch:
                if not args.follow or staged.exists():
                    raise ValueError("Inventario de generación incompleto")
                time.sleep(4)
                continue
            for data in pool.map(check_group, batch):
                results.update(data)
            done.update(r["file_name"] for r, _ in batch)
            print(len(done), len(results), flush=True)
    for _ in range(10):
        if staged.exists():
            break
        time.sleep(1)
    records = storage.read_label_rows(staged)
    assert len(records) == len(results) == len({r["sha256"] for r in records}) == 1000
    assert len(list((ROOT / "images").glob("*.jpg"))) == 1000
    assert len(train) == len(rows) and set(expected) == {r["file_name"] for r in rows}
    assert all(
        r["split"] == "train" and r["tower_id"] not in ["T02", "T05"] for r in rows
    )
    profile = storage.version(json.loads((CACHE / "calibration.json").read_text()))
    for v, (i, seed, row) in zip(records, plan(rows), strict=True):
        assert (
            v["tower_id"] == row["tower_id"]
            and v["source_file_name"] == row["file_name"]
        )
        assert v["seed"] == seed and v["profile_id"] == profile and v["renderer"] == 5
        assert v == json.loads(
            (
                CACHE / "rows" / (v["file_name"].split("/")[-1][:-4] + ".json")
            ).read_text()
        )
    report = summary([results[r["file_name"]] for r in records])
    report.update(
        towers=Counter(r["tower_id"] for r in records),
        sources=len(train),
        variants_per_source=Counter(expected.values()),
        styles=Counter(m["style"] for v in records for m in v["marks"]),
        density=Counter(len(v["marks"]) for v in records),
        paint=Counter(m["surface"] for v in records for m in v["marks"]),
    )
    storage.atomic_write(CACHE / "verification.json", json.dumps(report, indent=2))
    manifest = CENTER_SYNTHETIC_METADATA
    temp = manifest.with_name(".v5-staging.jsonl")
    storage.atomic_write(temp, staged.read_text())
    samples = load_center_regions(temp, "train")
    loaded = synthetic_rows([temp], train, manifest.parent)
    assert len(loaded) == len(samples) == 1000
    assert not any(
        load_center_regions(temp, s, required=False) for s in ["val", "test"]
    )
    for sample, rec, v in zip(samples, loaded, records, strict=True):
        assert (
            sample.path == (ROOT / v["file_name"]).resolve()
            and rec["objects"] == v["objects"]
        )
    assert {image_key(r): r for r in training_rows()} == train, "Cambió Train"
    if args.publish:
        with storage.file_lock(manifest.with_suffix(".jsonl.lock")):
            temp.replace(manifest)
    else:
        temp.unlink()
    print("OK", report["centers"], report["visual"])


if __name__ == "__main__":
    main()
