"""Ejercita recortes reales, aumentaciones y muestreo en un subconjunto pareado."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.pipelines.center_detection.wear_compare import inventory, run
from src.models.center_detection.dataset import CenterDataModule
from src.preprocessing.center_detection import prepare_data
from src.utils.config import load_config


def check(name):
    with TemporaryDirectory() as tmp:
        out = Path(tmp).resolve()
        inventory(name, out)
        real = run.read_label_rows(out / "real.jsonl")
        variants = run.read_label_rows(out / "synthetic.jsonl")
        subset = [
            next(r for r in variants if r["tower_id"] == t) for t in ["T01", "T04"]
        ]
        selected = {r["source_file_name"] for r in subset}
        originals = [r for r in real if r["file_name"] in selected]
        originals.append(
            next(r for r in real if r["split"] == "val" and r["objects"]["center"])
        )
        run.write_manifest(out / "real.jsonl", originals)
        run.write_manifest(out / "synthetic.jsonl", subset)
        metadata = prepare_data(
            out / "real.jsonl",
            out / "dataset",
            synthetic_data=out / "synthetic.jsonl",
            pair_synthetic_windows=True,
        )
        cfg = load_config(run.CONFIG)["common"]
        data = CenterDataModule(
            metadata,
            1024,
            4,
            2,
            augmentations=cfg["augmentations"],
            synthetic_fraction=cfg["synthetic_fraction"],
            balance_towers=False,
            match_real_epoch_size=True,
        )
        records = run.read_label_rows(metadata)
        real_n = sum(r["source"] == "real" and r["split"] == "train" for r in records)
        sampler = data.train_sampler
        assert len(sampler) == real_n
        assert abs(float(sampler.weights[real_n:].sum()) - 0.25) < 1e-6
        torch.manual_seed(42)
        for index in (0, real_n):
            tensor, *_targets = data.train_dataset[index]
            assert tensor.shape == (3, 1024, 1024) and torch.isfinite(tensor).all()
        print(name, len(records), real_n, flush=True)
        return [
            (r["crop_origin"], r["objects"], r.get("ignore_regions_xyxy"))
            for r in records
        ]


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = {name: check(name) for name in ("previous", "dark", "calibrated")}
    assert results["dark"] == results["calibrated"]
    print("Recortes y etiquetas pareados OK")
