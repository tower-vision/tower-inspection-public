"""Comprobaciones sobre los archivos que recibe quien clona el repositorio."""

import json
import re
import subprocess
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / ".git").exists(), "Requiere un clon de Git")
    def test_private_data_stays_out_of_git(self):
        paths = subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "data/",
                "artifacts/",
                "weights/",
                ":(glob)**/metadata_center*.json*",
            ],
            cwd=ROOT,
        )
        self.assertFalse(paths, "Hay datos de trabajo en el índice de Git")

    def test_local_links(self):
        # En un clon interesa lo que se distribuye, incluso si hay datos
        # descargados en carpetas ignoradas. En el ZIP no existe el índice.
        tracked = None
        if (ROOT / ".git").exists():
            names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
            files = {ROOT / name for name in names.decode().split("\0") if name}
            tracked = files | {parent for file in files for parent in file.parents}
        for pattern in ("*.md", "docs/*.md", "notebooks/*.md", "expo/*.html"):
            for page in ROOT.glob(pattern):
                text = page.read_text(encoding="utf-8")
                links = re.findall(r"\]\(([^)\s]+)\)", text)
                links += re.findall(r'(?:href|src)="([^"]+)"', text)
                for link in links:
                    target = urlsplit(link)
                    if target.scheme or target.netloc:
                        continue
                    with self.subTest(page=page.name, link=link):
                        path = (
                            page.parent / unquote(target.path) if target.path else page
                        )
                        if tracked is None:
                            self.assertTrue(path.exists(), path)
                        else:
                            self.assertTrue(path.resolve() in tracked, path)
                        if target.fragment and path.suffix == ".md":
                            headings = re.findall(
                                r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M
                            )
                            anchors = {
                                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                for h in headings
                            }
                            self.assertIn(unquote(target.fragment), anchors)

    def test_notebook_outputs(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertTrue(notebook["cells"])
                errors = [
                    i
                    for i, cell in enumerate(notebook["cells"])
                    if any(o["output_type"] == "error" for o in cell.get("outputs", []))
                ]
                self.assertFalse(errors, f"Celdas con errores en {path.name}: {errors}")
