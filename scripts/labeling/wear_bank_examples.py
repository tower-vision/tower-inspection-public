"""Control visual de ocho casos V5 sobre fotografías reales de Train."""

import json

from PIL import Image, ImageDraw, ImageFont

from scripts.labeling.wear_bank import CACHE, RAW, ROOT, storage, wear
from scripts.labeling.wear_examples import annotated, patch


def main():
    rows = storage.read_label_rows(CACHE / "staged.jsonl")
    parents = {
        r["file_name"]: r for r in json.loads((CACHE / "sources.json").read_text())
    }
    cases = [
        ("flake", "T01", "red"),
        ("flake", "T04", "white"),
        ("edge", "T04", "red"),
        ("collar", "T01", "red"),
        ("score", "T01", "red"),
        ("seam", "T04", "red"),
        ("rub", "T04", "red"),
        ("cluster", "T04", "red"),
    ]
    sheet = Image.new("RGB", (1060, 80 + len(cases) * 219), "#f5f6f4")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("Arial.ttf", 19)
    except OSError:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)

    def title(x, y, s):
        draw.text((x, y), s, fill="#123746", font=font)

    title(
        16,
        8,
        "V5    /    Verde = nuevo     ·     Celeste = manual     ·     Amarillo = zona dudosa",
    )
    for i, t in enumerate(
        ["Real en la misma foto", "Original", "Variante", "Centros y dudas"]
    ):
        title(16 + i * 260, 43, t)
    used = set()
    for i, (style, tower, color) in enumerate(cases):
        options = []
        for idx, r in enumerate(rows, 1):
            if r["tower_id"] != tower or r["source_file_name"] in used:
                continue
            parent = parents[r["source_file_name"]]
            if not parent["objects"]["center"]:
                continue
            for m in r["marks"]:
                if m["style"] == style and m["surface"] == color:
                    options.append((idx, r, m))
        idx, r, m = min(options, key=lambda v: abs(abs(v[2]["delta"]) - 35))
        parent = parents[r["source_file_name"]]
        used.add(parent["file_name"])
        origin = RAW / parent["file_name"]
        p = m["centers"][0]
        real = min(
            parent["objects"]["center"],
            key=lambda c: (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2,
        )
        synthetic = patch(ROOT / r["file_name"], p)
        panels = [
            patch(origin, real),
            patch(origin, p),
            synthetic,
            annotated(synthetic, p, r, parent),
        ]
        y = 74 + i * 219
        for j, im in enumerate(panels):
            sheet.paste(im, (16 + 260 * j, y))
        title(
            16,
            y + 192,
            f"{tower}    /    #{idx:04d}    /    {(wear.LABELS | wear.JOINT_LABELS)[style]}    /    {len(r['marks'])} deterioros agregados en la foto",
        )
    sheet.save(CACHE / "ejemplos.png")


if __name__ == "__main__":
    main()
