"""Terrain tiles: the national LiDAR model (LAKI III, 0.5 m), in 1 km squares.

A tile is an ASCII grid inside `<north km>_<east km>.zip`, in Stereo 70 (EPSG:3844). It is read from the local
folders when they have it; otherwise it is downloaded once from the project's public copy and kept. Tiles of another
terrain model may have cells of 0.25, 0.5, 1 or 2 m.
"""
import collections
import functools
import json
import math
import os
import pickle
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MIRROR = "https://github.com/ObuObuHub/tumulus-lidar-tiles/releases/download"
AGENT = {"User-Agent": "mound-scanner"}
SIZES = (4000, 2000, 1000, 500)      # cells to a kilometre that can be read

# one: mean height of each 1 m cell; two: of each 2 m cell (NaN where nothing was measured);
# valid: how many of the four 0.5 m points of a 1 m cell were measured (None when all of them were)
Tile = collections.namedtuple("Tile", "one two valid")


class DownloadError(RuntimeError):
    """The tile exists, but it could not be fetched."""


def reduce(grid):
    """Heights of a square kilometre (NaN = not measured), in cells of 0.25-2 m -> Tile."""
    if len(grid) >= 4000:
        grid = _coarser(grid[:4000, :4000], 2)
    if len(grid) < 2000:
        return _enlarge(grid)
    grid = grid[:2000, :2000]
    ok = np.isfinite(grid)
    if ok.all():
        return Tile(grid.reshape(1000, 2, 1000, 2).mean((1, 3)), grid.reshape(500, 4, 500, 4).mean((1, 3)), None)
    if not ok.any():
        return Tile(np.full((1000, 1000), np.nan, np.float32), np.full((500, 500), np.nan, np.float32),
                    np.zeros((1000, 1000), np.uint8))
    return Tile(_coarser(grid, 2), _coarser(grid, 4), ok.reshape(1000, 2, 1000, 2).sum((1, 3)).astype(np.uint8))


def _coarser(grid, k):
    """Mean of each k x k cells, over those that were measured."""
    shape, ok = (grid.shape[0] // k, k, grid.shape[1] // k, k), np.isfinite(grid)
    count = ok.reshape(shape).sum((1, 3))
    total = np.where(ok, grid, 0).reshape(shape).sum((1, 3))
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def _enlarge(grid):
    """The same from cells of 1 or 2 m."""
    if len(grid) == 1000:
        one, two = np.array(grid, np.float32), _coarser(grid, 2)
    else:                                        # 1 m cells between the 2 m ones: a quarter of the way to the neighbour
        two = np.array(grid, np.float32)
        z = np.pad(two, 1, mode="edge")
        for _ in range(2):
            near, far = np.repeat(z[1:-1], 2, 0), np.empty((2 * (len(z) - 2), z.shape[1]), np.float32)
            far[::2], far[1::2] = z[:-2], z[2:]
            z = np.where(np.isfinite(far), 0.75 * near + 0.25 * far, near).T
        one = z.astype(np.float32)
    ok = np.isfinite(one)
    return Tile(one, two, None if ok.all() else 4 * ok.astype(np.uint8))


def heights(path):
    """Heights as they are in a .zip (ASCII grid) or a .npy array; NaN = not measured."""
    if path.endswith(".npy"):
        grid = np.load(path, mmap_mode="r")
        cells = min(grid.shape)
    else:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".asc")]
            if not names:
                raise ValueError(f"{path}: no .asc grid inside")
            raw = z.read(names[0])
        header, at = {}, 0
        while True:                              # the header ends at the first line that starts with a number
            end = raw.find(b"\n", at)
            word = raw[at:end if end > 0 else None].split()
            if len(word) != 2 or not word[0][:1].isalpha():
                break
            header[word[0].decode().lower()] = float(word[1].replace(b",", b"."))
            at = end + 1
        rows, cols = int(header["nrows"]), int(header["ncols"])
        cells = round(1000 / header.get("cellsize", 0.5))
        grid = np.fromstring(raw[at:].replace(b",", b"."), sep=" ", dtype=np.float32)
        if grid.size < rows * cols or min(rows, cols) < cells:
            raise ValueError(f"{path}: {grid.size} heights for a grid of {rows} x {cols}")
        grid = grid[:rows * cols].reshape(rows, cols)
        grid[grid == header.get("nodata_value", -9999)] = np.nan
    for n in SIZES:
        if n <= cells < n + 10:                  # some grids have one more row and column, shared with the neighbour
            return grid[:n, :n]
    raise ValueError(f"{path}: {cells} cells to a kilometre; the scanner reads cells of 0.25, 0.5, 1 or 2 m")


def read(path):
    return reduce(np.asarray(heights(path)))


def around(path, squares):
    """Parts of one tile in its own cells: for each (east, north, half), in m from the tile's south-west corner, the cells of
    the square around that point which lie in this tile, as (cells to 1 km, first row, first column, heights, middle).
    The middle is the point, or the corner of cells next to it."""
    grid, out = heights(path), []
    n = len(grid)
    for east, north, half in squares:
        top, left, size = (math.floor(v * n / 1000 + 0.5) for v in (1000 - north - half, east - half, 2 * half))
        r0, r1, c0, c1 = max(0, top), min(n, top + size), max(0, left), min(n, left + size)
        middle = (left + size / 2) * 1000 / n, 1000 - (top + size / 2) * 1000 / n
        out.append((n, r0 - top, c0 - left, np.array(grid[r0:max(r0, r1), c0:max(c0, c1)], np.float32), middle))
    return out


def _fetch(url, path, tries=3):
    """Download to `path`, whole or not at all. False if the server says the file does not exist."""
    part = f"{path}.{os.getpid()}.{threading.get_ident()}.part"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r, open(part, "wb") as f:
                size = r.headers.get("Content-Length")
                while block := r.read(1 << 20):
                    f.write(block)
            if size and os.path.getsize(part) != int(size):
                raise OSError("incomplete download")
            os.replace(part, path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            problem = e
        except (OSError, socket.timeout) as e:
            problem = e
        if attempt < tries - 1:
            time.sleep(2 ** attempt)
    raise DownloadError(f"{url}: {problem}")


class Tiles:
    """Where the terrain comes from.

    folders   local folders with <n>_<e>.zip or .npy tiles, searched first and never written to
    cache     where downloaded tiles are kept
    download  False = never use the network
    """

    def __init__(self, folders=(), cache=None, download=True, workers=None):
        self.folders = [os.path.abspath(os.path.expanduser(f)) for f in folders]
        for f in self.folders:
            if not os.path.isdir(f):
                raise FileNotFoundError(f"tile folder not found: {f}")
        self.cache = os.path.abspath(os.path.expanduser(cache or "~/.cache/mound-scanner"))
        self.download = download
        self.workers = workers or min(5, os.cpu_count() or 1)
        self._index = None
        self._recent = collections.OrderedDict()     # neighbouring work blocks share their border tiles
        self._lock = threading.Lock()

    @functools.cached_property
    def pictures(self):
        """The ground beyond the tiles, worked back from shaded pictures (see shaded.py); None without the network."""
        if not self.download:
            return None
        from .shaded import Pictures
        return Pictures(os.path.join(self.cache, "pictures"))

    def index(self):
        """Tiles of the public copy: {'<n>_<e>': [release, id]}."""
        with self._lock:
            if self._index is None:
                self._index = {}
                if self.download:
                    os.makedirs(self.cache, exist_ok=True)
                    path = os.path.join(self.cache, "index.json")
                    old = os.path.exists(path)
                    if not old or time.time() - os.path.getmtime(path) > 7 * 86400:
                        try:
                            _fetch(f"{MIRROR}/index/index.json", path)
                        except DownloadError:
                            if not old:
                                raise
                    with open(path) as f:
                        self._index = json.load(f)
            return self._index

    def local(self, n, e):
        for folder in [*self.folders, self.cache]:
            for ext in ("npy", "zip"):
                path = os.path.join(folder, f"{n}_{e}.{ext}")
                if os.path.exists(path):
                    return path
        return None

    def exists(self, n, e):
        """Is there terrain for this square kilometre, here or in the public copy?"""
        return self.local(n, e) is not None or f"{n}_{e}" in self.index()

    def fetch(self, n, e):
        """Path of the tile, downloading it if needed; None when there is no such tile."""
        path = self.local(n, e)
        if path or not self.download:
            return path
        entry = self.index().get(f"{n}_{e}")
        if not entry:
            return None
        path = os.path.join(self.cache, f"{n}_{e}.zip")
        return path if _fetch(f"{MIRROR}/{entry[0]}/{n}_{e}.zip", path) else None

    def load(self, keys, progress=lambda done, total: None):
        """{(n, e): Tile} for the tiles that exist, plus the list of those that could not be fetched or read."""
        out, failed, paths = {}, [], {}
        want = []
        for key in keys:
            if key in self._recent:
                self._recent.move_to_end(key)
                out[key] = self._recent[key]
            else:
                want.append(key)
        done = 0
        with ThreadPoolExecutor(8) as threads:
            jobs = {key: threads.submit(self.fetch, *key) for key in want}
            for key, job in jobs.items():
                try:
                    paths[key] = job.result()
                except DownloadError:
                    failed.append(key)
                done += 1
                progress(done, len(want))
        have = [k for k in want if paths.get(k)]
        for key, tile in zip(have, _read_all([paths[k] for k in have], self.workers)):
            if tile is None:                         # damaged file: drop our own copy, so that the next run fetches it again
                failed.append(key)
                if os.path.dirname(paths[key]) == self.cache:
                    os.remove(paths[key])
                continue
            out[key] = self._recent[key] = tile
        while len(self._recent) > 40:
            self._recent.popitem(last=False)
        return out, failed


    def whole(self, n, e, cells):
        """One tile in cells of 1000 / `cells` m; None when it is not here or cannot be read."""
        path = self.local(n, e)
        z = path and _or_none(heights, path)
        if z is None:
            return None
        k = len(z) // cells
        return _coarser(z, k) if k > 1 else np.repeat(np.repeat(z, cells // len(z), 0), cells // len(z), 1)

    def fine(self, places, half):
        """The terrain in its own cells, 0.5 m at the finest, of the square reaching `half` m to each side of each place
        (whole metres), as (heights, cell in m, east and north of the middle); NaN where there are none. The tiles were
        fetched before, by load()."""
        wanted, parts, out = {}, [[] for _ in places], []
        for i, (e, n) in enumerate(places):
            for kn in range((n - half - 1) // 1000, (n + half) // 1000 + 1):
                for ke in range((e - half - 1) // 1000, (e + half) // 1000 + 1):
                    path = self.local(kn, ke)
                    if path:
                        wanted.setdefault(path, []).append((i, 1000 * ke, 1000 * kn))
        jobs = [(path, [(places[i][0] - e, places[i][1] - n, half) for i, e, n in w]) for path, w in wanted.items()]
        for (path, w), found in zip(wanted.items(), _share(jobs, self.workers, _parts_or_none)):
            for (i, e, n), (cells, row, col, z, middle) in zip(w, found or ()):
                parts[i].append((cells, row, col, z, (e + middle[0], n + middle[1])))
        for place, found in zip(places, parts):
            cells = min([2000, *(p[0] for p in found)])
            whole, middle = np.full((2 * half * cells // 1000,) * 2, np.nan, np.float32), place
            for own, row, col, z, at in found:
                k = own // cells
                if k == 1:
                    middle = at
                else:
                    z = _coarser(z[:z.shape[0] // k * k, :z.shape[1] // k * k], k)
                whole[row // k:row // k + z.shape[0], col // k:col // k + z.shape[1]] = z
            out.append((whole, 1000 / cells, *middle))
        return out


def _read_all(paths, workers):
    """Tiles of these files, in the same order; None for a damaged file."""
    return [t and Tile(*t) for t in _share(paths, workers, _read_or_none)]


def _share(jobs, workers, work):
    """[work(job) for job in jobs]. Reading the text grids keeps Python busy, so many files are shared among separate
    processes, which run this file."""
    if len(jobs) < 8 or workers < 2:
        return [work(j) for j in jobs]

    def apart(part):
        task = pickle.dumps((work.__name__, part))
        return pickle.loads(subprocess.run([sys.executable, os.path.abspath(__file__)], input=task, stdout=subprocess.PIPE, check=True).stdout)

    out = [None] * len(jobs)
    with ThreadPoolExecutor(workers) as threads:
        for k, part in enumerate(threads.map(apart, [jobs[k::workers] for k in range(workers)])):
            out[k::workers] = part
    return out


def _or_none(work, *what):
    try:
        return work(*what)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        print(f"unreadable tile: {e}", file=sys.stderr, flush=True)
        return None


def _read_or_none(path):
    return _or_none(lambda: tuple(read(path)))


def _parts_or_none(job):
    return _or_none(around, *job)


if __name__ == "__main__":
    name, part = pickle.load(sys.stdin.buffer)
    pickle.dump([globals()[name](j) for j in part], sys.stdout.buffer, protocol=5)
