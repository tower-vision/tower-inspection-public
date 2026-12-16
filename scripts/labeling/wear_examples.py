"""Pares de control nativos. La columna de Train es otro punto de la misma foto."""

from PIL import Image, ImageDraw, ImageFont

from scripts.labeling.train_variants import RAW, wear
from scripts.labeling.wear_audit import REPORT
from scripts.labeling.wear_trial import DARK, OLD, ROOT, cohort, storage


def patch(path, center):
    x, y = map(round, center)
    with Image.open(path) as im:
        return (
            im.crop((x - 62, y - 48, x + 62, y + 48)).convert("RGB").resize((248, 192))
        )


def annotated(image, point, row, source):
    copy = image.copy()
    draw = ImageDraw.Draw(copy)

    def xy(x, y):
        return (x - point[0] + 62) * 2, (y - point[1] + 48) * 2

    for a, b, c, d in row.get("ignore_regions_xyxy", []):
        draw.rectangle((*xy(a, b), *xy(c, d)), outline="#ffcc00", width=2)
    for centers, color in [
        (source["objects"]["center"], "#63e5ff"),
        ([p for group in row["stroke_centers"] for p in group], "#64ff69"),
    ]:
        for a, b in centers:
            x, y = xy(a, b)
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), outline=color, width=2)
    return copy


def main():
    sources = cohort()
    rows = storage.read_label_rows(ROOT / "calibrated/metadata_center.jsonl")
    old = storage.read_label_rows(OLD)
    dark = storage.read_label_rows(DARK)
    cases = [
        ("flake", "T01", "red"),
        ("rub", "T04", "red"),
        ("seam", "T04", "red"),
        ("collar", "T01", "red"),
        ("score", "T04", "white"),
        ("edge", "T01", "red"),
        ("cluster", "T04", "red"),
    ]
    board = Image.new("RGB", (1540, 80 + 230 * len(cases)), "#f4f4f0")
    draw = ImageDraw.Draw(board)

    try:
        font = ImageFont.truetype("Arial.ttf", 19)
    except OSError:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)

    def title(x, y, s):
        draw.text((x, y), s, font=font, fill="#123746")

    for i, name in enumerate(
        [
            "Real de Train",
            "V4 anterior",
            "Original",
            "V4 oscuro",
            "Calibrado",
            "Calibrado + centros",
        ]
    ):
        title(10 + i * 255, 8, name)
    title(
        10,
        40,
        "Las dos primeras columnas son otras ubicaciones. Las cuatro siguientes comparten posición. Verde = nuevo, celeste = manual, amarillo = duda.",
    )
    used = set()
    for j, (style, tower, surface) in enumerate(cases):
        idx, m = next(
            (i, m)
            for i, r in enumerate(rows)
            if r["tower_id"] == tower
            and i not in used
            and sources[tower, r["source_file_name"]]["objects"]["center"]
            for m in r["marks"]
            if m["style"] == style and m["surface"] == surface
        )
        used.add(idx)
        r = rows[idx]
        source = sources[tower, r["source_file_name"]]
        p = m["centers"][0]
        photo = RAW / source["file_name"]
        earlier = next(
            (a for a in old[idx]["marks"] if a["style"] == style), old[idx]["marks"][0]
        )
        calibrated = patch(ROOT / "calibrated" / r["file_name"], p)
        panels = [
            patch(photo, source["objects"]["center"][0]),
            patch(OLD.parent / r["file_name"], earlier["centers"][0]),
            patch(photo, p),
            patch(DARK.parent / dark[idx]["image_root"] / r["file_name"], p),
            calibrated,
            annotated(calibrated, p, r, source),
        ]
        for i, im in enumerate(panels):
            board.paste(im, (10 + 255 * i, 80 + 230 * j))
        title(
            10,
            275 + 230 * j,
            f"{tower}   #{idx + 1:03d}   {(wear.LABELS | wear.JOINT_LABELS)[style]}   ({p[0]}, {p[1]})",
        )
    board.save(REPORT / "examples.png")


if __name__ == "__main__":
    main()
