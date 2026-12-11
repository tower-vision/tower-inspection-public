"""Guarda variantes RGB sin pérdida, compartiendo los bloques TIFF que no cambian."""

import ctypes
import os
import struct
import zlib
from pathlib import Path

import numpy as np


def clone_file(source: Path, target: Path):
    """Clona por copia en escritura. Los dos archivos se pueden abrir por separado."""
    library = ctypes.CDLL(None, use_errno=True)
    try:
        clone = library.clonefile
    except AttributeError as error:
        raise OSError(
            "Esta exportación requiere un volumen APFS con clonefile."
        ) from error
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clone.restype = ctypes.c_int
    if clone(os.fsencode(source), os.fsencode(target), 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


class TiledTiff:
    """TIFF RGB de 8 bits con teselas Deflate. Las variantes solo reescriben teselas editadas."""

    tile_size = 64

    def __init__(self, path, source):
        self.path = path
        self.width, self.height = source.size
        self.cols = (self.width + self.tile_size - 1) // self.tile_size
        self.rows = (self.height + self.tile_size - 1) // self.tile_size
        self.count = self.cols * self.rows
        field_count = 13
        bits_at = 8 + 2 + 12 * field_count + 4
        tables_at = bits_at + 6
        self.offsets_at = tables_at if self.count > 1 else 10 + 10 * 12 + 8
        self.sizes_at = (
            tables_at + 4 * self.count if self.count > 1 else 10 + 11 * 12 + 8
        )
        # Valores SHORT caben directamente en el campo de valor del IFD.
        fields = [
            (256, 4, 1, self.width),
            (257, 4, 1, self.height),
            (258, 3, 3, bits_at),
            (259, 3, 1, 8),
            (262, 3, 1, 2),
            (277, 3, 1, 3),
            (284, 3, 1, 1),
            (317, 3, 1, 2),
            (322, 4, 1, self.tile_size),
            (323, 4, 1, self.tile_size),
            (324, 4, self.count, self.offsets_at if self.count > 1 else 0),
            (325, 4, self.count, self.sizes_at if self.count > 1 else 0),
            (339, 3, 1, 1),
        ]
        with path.open("wb") as stream:
            stream.write(struct.pack("<2sHIH", b"II", 42, 8, len(fields)))
            for field in fields:
                stream.write(struct.pack("<HHII", *field))
            stream.write(struct.pack("<IHHH", 0, 8, 8, 8))
            if self.count > 1:
                stream.write(bytes(8 * self.count))
            offsets = []
            sizes = []
            for tile in range(self.count):
                data = self._encode_tile(source, tile)
                offsets.append(stream.tell())
                sizes.append(len(data))
                stream.write(data)
            stream.seek(self.offsets_at)
            stream.write(struct.pack(f"<{self.count}I", *offsets))
            stream.seek(self.sizes_at)
            stream.write(struct.pack(f"<{self.count}I", *sizes))

    def _encode_tile(self, image, tile):
        side = self.tile_size
        x, y = (tile % self.cols) * side, (tile // self.cols) * side
        pixels = np.array(image.crop((x, y, x + side, y + side)), dtype=np.uint8)
        # Predictor horizontal de TIFF para cada canal, módulo 256.
        pixels[:, 1:] -= pixels[:, :-1].copy()
        return zlib.compress(pixels.tobytes(), level=1)

    def write_variant(self, target, image, boxes):
        """Cada caja (x0, y0, x1, y1) describe un parche modificado."""
        side = self.tile_size
        dirty = {
            row * self.cols + column
            for left, top, right, bottom in boxes
            for row in range(top // side, (bottom - 1) // side + 1)
            for column in range(left // side, (right - 1) // side + 1)
        }
        clone_file(self.path, target)
        with target.open("r+b") as stream:
            for tile in sorted(dirty):
                data = self._encode_tile(image, tile)
                stream.seek(0, os.SEEK_END)
                offset = stream.tell()
                stream.write(data)
                stream.seek(self.offsets_at + 4 * tile)
                stream.write(struct.pack("<I", offset))
                stream.seek(self.sizes_at + 4 * tile)
                stream.write(struct.pack("<I", len(data)))
