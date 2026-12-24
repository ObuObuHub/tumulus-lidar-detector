"""Terrain as a GeoTIFF for QGIS and other GIS programs, written row by row, so that a large area needs little memory."""
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

NONE = -9999.0
STRIP = 250     # rows packed together


def write(path, rows, height, width, west, north, cell, epsg=3844):
    """rows: iterable of float32 arrays (any number of rows each, together `height`), from north to south; NaN = no data."""
    with open(path, "wb") as f, ThreadPoolExecutor(4) as threads:
        f.write(struct.pack("<2sHI", b"II", 42, 0))
        starts, sizes = [], []
        for packed in _in_order(threads, _strips(rows, height, width)):
            starts.append(f.tell())
            sizes.append(len(packed))
            f.write(packed)
        tags = [(256, "I", [width]), (257, "I", [height]), (258, "H", [32]), (259, "H", [8]), (262, "H", [1]), (273, "I", starts), (277, "H", [1]),
                (278, "I", [STRIP]), (279, "I", sizes), (317, "H", [3]), (339, "H", [3]), (33550, "d", [cell, cell, 0.0]),
                (33922, "d", [0.0, 0.0, 0.0, west, north, 0.0]), (34735, "H", [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]),
                (42113, "s", f"{NONE:g}\0".encode())]
        kinds, table = {"s": 2, "H": 3, "I": 4, "d": 12}, b""
        for tag, kind, values in tags:
            data = values if kind == "s" else struct.pack(f"<{len(values)}{kind}", *values)
            if len(data) > 4:
                f.write(b"\0" * (f.tell() % 2))
                at = f.tell()
                f.write(data)
                data = struct.pack("<I", at)
            table += struct.pack("<HHI", tag, kinds[kind], len(values)) + data.ljust(4, b"\0")
        f.write(b"\0" * (f.tell() % 2))
        at = f.tell()
        f.write(struct.pack("<H", len(tags)) + table + struct.pack("<I", 0))
        f.seek(4)
        f.write(struct.pack("<I", at))


def _strips(rows, height, width):
    kept, done = np.zeros((0, width), np.float32), 0
    for part in rows:
        kept = np.vstack([kept, part])
        while len(kept) >= STRIP:
            yield kept[:STRIP]
            kept, done = kept[STRIP:], done + STRIP
    if len(kept):
        yield kept
    if done + len(kept) != height:
        raise ValueError(f"{done + len(kept)} rows instead of {height}")


def _pack(z):
    """Floating point prediction (TIFF predictor 3): bytes of equal weight side by side, each as its change from the one before."""
    z = np.where(np.isfinite(z), z, NONE).astype(">f4")
    b = z.view(np.uint8).reshape(len(z), z.shape[1], 4).transpose(0, 2, 1).reshape(len(z), -1)
    return zlib.compress(np.diff(b, axis=1, prepend=np.uint8(0)).tobytes(), 6)


def _in_order(threads, strips):
    waiting = []
    for z in strips:
        waiting.append(threads.submit(_pack, z))
        if len(waiting) > 8:
            yield waiting.pop(0).result()
    for job in waiting:
        yield job.result()
