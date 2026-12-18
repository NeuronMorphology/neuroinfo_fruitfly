"""Raw FlyLight ``.h5j`` stacks as viewer samples (dataset ``h5j``), decoded with no preprocessing.

Every ``H5J_ROOT/**/*.h5j`` (the flylight-mcfo download cache, ``downloads/<release>/<line>/<stack>.h5j``) is a
sample of dataset ``h5j``, split ``test``, named like the zarr ``flylight-mcfo convert`` makes from it
(``stem_from_h5j``), so an h5j and its converted zarrs pair up by name.

An h5j is HDF5 holding one H.265 video stream per channel, one frame per Z slice. On first open,
``ensure_decoded`` decodes it into a cache zarr, so the normal zarr slice / MIP / 3D code serves it:

- every channel is kept, the reference channel included; signal channels come first in file order and the
  reference last, so RGB ("All") shows the 3 channels ``convert`` keeps and channel 3 is the reference;
- values are the decoded 12-bit values (0-4095) in uint16: no bit reduction, no resampling, no normalization;
- the decode loop is the one in ``flylight_mcfo.h5j.read_h5j`` (tests/web_server/test_h5j_source.py checks
  that both give the same arrays), run one channel at a time to bound memory.

The cache zarr lives in ``H5J_CACHE_DIR`` (node-local ``$SLURM_TMPDIR`` under SLURM). Its name hashes the
source path, size and mtime, so a re-downloaded stack gets a fresh entry. Only the ``H5J_CACHE_KEEP`` most
recently opened entries stay on disk.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from config import H5J_CACHE_DIR, H5J_CACHE_KEEP, H5J_ROOT, repo_rel

_logger = logging.getLogger("uvicorn.error")

H5J_SPLIT = "test"
RAW_KEY = "volumes/raw"
# (C, Z, Y, X) chunks of the cache zarr (clipped to the volume); blosc lz4 level 1 is fast to write and the
# copy only lives on local disk.
_CHUNKS_ZYX = (64, 256, 256)
_PARTIAL = ".partial"
_PARTIAL_STALE_S = 3600
# Do not re-touch an entry's mtime (its last-access time for eviction) more often than this.
_TOUCH_EVERY_S = 60.0
_STAT_PERCENTILES = (50.0, 99.0, 99.9)

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_evict_guard = threading.Lock()


# ------------------------------------------------------------------ naming / scan

def stem_from_h5j(name: str) -> str:
    """``…-unaligned_stack.h5j`` -> ``…-unaligned``; ``…-aligned_stack.h5j`` -> ``…``.

    Same rule as ``flylight_mcfo.h5j.stem_from_h5j`` (which names the converted zarrs).
    """
    for suffix, repl in (("-unaligned_stack.h5j", "-unaligned"), ("-aligned_stack.h5j", "")):
        if name.endswith(suffix):
            return name[: -len(suffix)] + repl
    return Path(name).stem


def scan(root: Path | None = None) -> dict[str, Path]:
    """Sample name -> h5j path for every ``*.h5j`` under ``root`` (default ``H5J_ROOT``).

    Folders and files are visited in sorted order; when two stacks share a name (the same image in two
    release folders) the first wins and the other is logged. ``*.h5j.partial`` downloads are skipped.
    """
    root = Path(root) if root is not None else H5J_ROOT
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if not fn.endswith(".h5j") or fn.startswith("."):
                continue
            path = Path(dirpath) / fn
            stem = stem_from_h5j(fn)
            if stem in found:
                _logger.warning("h5j %s duplicates %s; ignoring it", path, found[stem])
                continue
            found[stem] = path
    return found


def cache_path(src: Path) -> Path:
    """Cache zarr of ``src``: ``H5J_CACHE_DIR/<hash of path, size, mtime>_<stem>.zarr``."""
    src = Path(src)
    try:
        st = src.stat()
        ident = f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        ident = str(src.resolve())
    digest = hashlib.sha1(ident.encode("utf-8")).hexdigest()[:12]
    return H5J_CACHE_DIR / f"{digest}_{stem_from_h5j(src.name)}.zarr"


# ------------------------------------------------------------------ decode

def _str(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def _plain(v):
    """HDF5 attribute -> JSON-able Python value."""
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()] if v.dtype.kind == "S" else v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def pix_fmt_bits(pix_fmt: str) -> int | None:
    """Bits per sample of a pixel format name: ``gray12le`` -> 12, ``gray`` -> 8."""
    digits = "".join(ch for ch in pix_fmt if ch.isdigit())
    if digits:
        return int(digits)
    return 8 if pix_fmt.startswith("gray") or pix_fmt.startswith("yuv") else None


def decode_channel(stream: bytes, n: int, h: int, w: int) -> tuple[np.ndarray, str]:
    """One h5j channel's H.265 stream -> ((n, h, w) uint16, pixel format). The loop of ``read_h5j``."""
    import av

    out = np.zeros((n, h, w), np.uint16)
    c = av.open(io.BytesIO(stream))
    try:
        pix_fmt = str(c.streams.video[0].codec_context.pix_fmt)
        for z, frame in enumerate(c.decode(video=0)):
            if z >= n:
                break
            a = frame.to_ndarray()
            out[z] = (a if a.ndim == 2 else a[..., 0])[:h, :w]
    finally:
        c.close()
    return out, pix_fmt


def channel_order(kinds: list[str]) -> list[int]:
    """Indices of the stored channels: signal channels in file order, then reference channels."""
    signal = [i for i, k in enumerate(kinds) if k != "reference"]
    return signal + [i for i, k in enumerate(kinds) if k == "reference"]


def channel_stats(chan: np.ndarray, slab: int = 16) -> dict:
    """min / max / nearest-rank percentiles of a (Z, Y, X) uint16 channel, from a slab-wise histogram."""
    hist = np.zeros(65536, np.int64)
    for z in range(0, chan.shape[0], slab):
        hist += np.bincount(chan[z:z + slab].ravel(), minlength=65536)[:65536]
    nz = np.flatnonzero(hist)
    if nz.size == 0:
        return {"min": 0, "max": 0, **{f"p{p:g}": 0 for p in _STAT_PERCENTILES}}
    cum = np.cumsum(hist)
    total = int(cum[-1])
    stats = {"min": int(nz[0]), "max": int(nz[-1])}
    for p in _STAT_PERCENTILES:
        rank = max(1, int(np.ceil(p / 100.0 * total)))
        stats[f"p{p:g}"] = int(np.searchsorted(cum, rank))
    return stats


def _decode_to_zarr(src: Path, dest: Path) -> None:
    """Decode every channel of ``src`` into the zarr ``dest`` (written as ``<dest>.partial``, then renamed)."""
    import h5py
    import zarr
    from zarr.codecs import BloscCodec

    t0 = time.perf_counter()
    tmp = dest.with_name(dest.name + _PARTIAL)
    if tmp.exists():
        shutil.rmtree(tmp)
    dest.parent.mkdir(parents=True, exist_ok=True)
    st = src.stat()

    with h5py.File(src, "r") as f:
        ch = f["Channels"]
        h, w, n = (int(np.ravel(ch.attrs[k])[0]) for k in ("height", "width", "frames"))
        names = sorted(k for k in ch.keys() if k.startswith("Channel_"))
        kinds = [_str(ch[k].attrs.get("content_type", b"signal")) for k in names]
        order = channel_order(kinds)
        h5_attrs = {k: _plain(v) for k, v in f.attrs.items()}

        root = zarr.open_group(str(tmp), mode="w")
        arr = root.require_group("volumes").create_array(
            "raw",
            shape=(len(order), n, h, w),
            chunks=(1, min(_CHUNKS_ZYX[0], n), min(_CHUNKS_ZYX[1], h), min(_CHUNKS_ZYX[2], w)),
            dtype="uint16",
            compressors=BloscCodec(cname="lz4", clevel=1, shuffle="bitshuffle"),
            fill_value=0,
        )
        pix_fmts: list[str] = []
        stats: list[dict] = []
        for j, i in enumerate(order):
            vol, pix_fmt = decode_channel(ch[names[i]][()].tobytes(), n, h, w)
            arr[j] = vol
            pix_fmts.append(pix_fmt)
            stats.append(channel_stats(vol))
            del vol

    bits = max((b for b in (pix_fmt_bits(p) for p in pix_fmts) if b), default=None)
    vox = h5_attrs.get("voxel_size")
    try:
        vox = [float(v) for v in np.ravel(vox)[:3]] if vox is not None else None
    except (TypeError, ValueError):
        vox = None
    attrs = {
        "h5j_source": repo_rel(src),
        "h5j_bytes": int(st.st_size),
        "h5j_mtime": st.st_mtime,
        "h5j_attrs": h5_attrs,
        "channel_kinds": [kinds[i] for i in order],
        "source_channels": [names[i] for i in order],
        "pix_fmt": pix_fmts,
        "channel_stats": stats,
        "bits": bits,
        "raw_value_max": (2 ** bits - 1) if bits else None,
        "objective": h5_attrs.get("objective"),
        "area": h5_attrs.get("area"),
        "channel_spec": h5_attrs.get("channel_spec"),
        "decoded_by": "web/server/services/h5j_source.py (PyAV, flylight_mcfo.h5j.read_h5j loop, all channels)",
    }
    if vox and len(vox) == 3 and all(v > 0 for v in vox):
        attrs["voxel_size_um"] = vox
    attrs["decode_s"] = round(time.perf_counter() - t0, 2)
    root.attrs.update(attrs)
    os.replace(tmp, dest)
    _logger.info(
        "h5j decoded %s -> %s: shape %s, kinds %s, %s, %.1f s",
        src.name, dest, (len(order), n, h, w), attrs["channel_kinds"], pix_fmts, attrs["decode_s"],
    )


# ------------------------------------------------------------------ cache

def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = threading.Lock()
        return lock


def _touch(path: Path) -> None:
    try:
        if time.time() - path.stat().st_mtime > _TOUCH_EVERY_S:
            os.utime(path)
    except OSError:
        pass


def _evict(keep: Path) -> None:
    """Delete all but the ``H5J_CACHE_KEEP`` most recently used cache zarrs (never ``keep``) and stale partials."""
    with _evict_guard:
        try:
            entries = [p for p in H5J_CACHE_DIR.iterdir() if p.is_dir()]
        except OSError:
            return
        now = time.time()
        for p in entries:
            if p.name.endswith(_PARTIAL) and now - p.stat().st_mtime > _PARTIAL_STALE_S:
                shutil.rmtree(p, ignore_errors=True)
        done = sorted(
            (p for p in entries if p.name.endswith(".zarr")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in done[H5J_CACHE_KEEP:]:
            if p != keep:
                _logger.info("h5j cache: evicting %s", p)
                shutil.rmtree(p, ignore_errors=True)


def ensure_decoded(src: Path) -> Path:
    """Path of the decoded cache zarr of ``src``, decoding it first if needed (blocks; ~5-20 s)."""
    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(f"h5j not found: {src}")
    dest = cache_path(src)
    with _lock_for(dest.name):
        if dest.is_dir():
            _touch(dest)
            return dest
        _decode_to_zarr(src, dest)
    _evict(keep=dest)
    return dest


def h5j_info(attrs: dict) -> dict | None:
    """Meta block for a decoded h5j (None for other zarrs)."""
    if "h5j_source" not in attrs:
        return None
    return {
        "source": attrs.get("h5j_source"),
        "file_bytes": attrs.get("h5j_bytes"),
        "pix_fmt": attrs.get("pix_fmt"),
        "bits": attrs.get("bits"),
        "channel_spec": attrs.get("channel_spec"),
        "source_channels": attrs.get("source_channels"),
        "channel_stats": attrs.get("channel_stats"),
        "decode_s": attrs.get("decode_s"),
    }
