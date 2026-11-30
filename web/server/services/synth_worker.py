"""Worker side of the Synthetic tab: generate one simple_tubes sample and write the preview.

Runs in a spawned child process (see ``services/synth_preview.py``) so the CPU-heavy
generator never blocks the API process. It calls the real generator
(``synthetic.simple_tubes.render.make_sample``), so a preview is exactly the sample that
``generate.py render`` would write for the same seed, index and parameters.

Output, in ``job["out_dir"]``:
  <id>.zarr       volumes/raw (3,Z,Y,X) uint8 0..15 (attrs clipmax=15) and
                  volumes/gt_instances (N,Z,Y,X) uint8, channel n holds n + 1 (as the datasets)
  <id>_mip.png    raw MIP | GT MIP side by side (the viewer's MIP strip crops the halves)
  <id>.json       summary returned to the client (stats, timings, resolved parameters)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SPATIAL_CHUNKS = (64, 64, 64)   # raw, as the generated datasets
# gt_instances: N mostly empty channels. The viewer's GT overlay reads every chunk of every
# channel and pays per chunk, so fewer, larger chunks than the datasets' 64^3.
GT_CHUNKS = (64, 256, 256)
CLIPMAX = 15
# zarr_reader._GT_CHANNEL_LABEL_STRIDE: the 3D GT overlay colours channel n by label
# (n + 1) + n * stride, so the MIP below uses the same ids and colours.
_GT_LABEL_STRIDE = 1000


def _generator():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from synthetic.simple_tubes import generate, layout, render

    return generate, layout, render


def generate_preview(job: dict) -> dict:
    """job = {id, out_dir, dataset, preset, seed, index, geometry, render, noise}."""
    generate, layout, render = _generator()
    t0 = time.perf_counter()
    gp, rp, npar = generate.make_params(job["preset"], {g: job.get(g) or {} for g in
                                                       generate.PARAM_GROUPS})
    sample = render.make_sample(int(job["index"]), int(job["seed"]), gp, rp, npar)
    t_gen = time.perf_counter() - t0

    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = job["id"]
    final = out_dir / f"{pid}.zarr"
    partial = out_dir / f"{pid}.zarr.partial"
    t1 = time.perf_counter()
    try:
        write_times = _write_zarr(partial, sample, layout.BASE_ATTRS, job["dataset"])
        t_mip = time.perf_counter()
        _write_mip(out_dir / f"{pid}_mip.png", sample)
        write_times["mip_s"] = round(time.perf_counter() - t_mip, 2)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    t_write = time.perf_counter() - t1

    t2 = time.perf_counter()
    summary = _summary(sample, job, gp, rp, npar)
    t_stats = time.perf_counter() - t2
    summary["timings"] = {
        "generate_s": round(t_gen, 2),
        "write_s": round(t_write, 2),
        **write_times,
        "stats_s": round(t_stats, 2),
        "total_s": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / f"{pid}.json", "w") as f:
        json.dump(summary, f)
    os.rename(partial, final)   # the preview exists for the API once the zarr has its name
    return summary


# ---------------------------------------------------------------- writing

def _write_zarr(path: Path, sample: dict, base_attrs: dict, dataset: str) -> dict:
    import numcodecs
    import zarr

    shape = tuple(sample["shape"])
    comp = numcodecs.Blosc(cname="lz4", clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    root.attrs.update({
        **base_attrs,
        "simple_tubes": {
            "dataset": dataset,
            "index": sample["index"],
            "base_seed": sample["base_seed"],
            "seed": sample["seed"],
            "shape": list(shape),
            "params": sample["params"],
            "noise": sample["noise"],
            "instances": [{k: inst[k] for k in ("label", "colour", "level", "level_min",
                                                 "level_max", "voxels") if k in inst}
                          for inst in sample["instances"]],
        },
    })
    vol = root.create_group("volumes")
    t0 = time.perf_counter()
    raw = vol.create_array("raw", shape=sample["raw"].shape, dtype="uint8",
                           chunks=(3, *SPATIAL_CHUNKS), compressors=comp, fill_value=0,
                           config={"write_empty_chunks": False})
    raw[...] = sample["raw"]
    raw.attrs["clipmax"] = CLIPMAX
    t1 = time.perf_counter()
    flats = sample["flats"]
    vol.create_array("gt_instances", shape=(len(flats), *shape), dtype="uint8",
                     chunks=(1, *GT_CHUNKS), compressors=comp, fill_value=0,
                     config={"write_empty_chunks": False})
    _write_gt_chunks(path / "volumes" / "gt_instances", flats, shape, comp)
    return {"raw_s": round(t1 - t0, 2), "gt_s": round(time.perf_counter() - t1, 2)}


def _write_gt_chunks(arr_dir: Path, flats, shape, comp) -> None:
    """Write only the chunks each neuron touches, as zarr v2 chunk files.

    Assigning a dense channel through zarr visits every chunk of the channel (~0.4 s per
    neuron at 64^3, mostly empty chunks); a neuron touches a fraction of them. A v2 chunk is
    the compressor's encoding of the full C-order chunk (edge chunks padded with the fill
    value 0) under key "<c>.<z>.<y>.<x>" ("dimension_separator" from .zarray).
    """
    meta = json.loads((arr_dir / ".zarray").read_text())
    sep = meta.get("dimension_separator") or "."
    if meta["chunks"][0] != 1 or meta.get("filters") or meta.get("order", "C") != "C":
        raise RuntimeError(f"unexpected gt_instances metadata: {meta}")
    chunks = tuple(int(c) for c in meta["chunks"][1:])
    cz, cy, cx = chunks
    ncy, ncx = -(-shape[1] // cy), -(-shape[2] // cx)

    def write_channel(n):
        flat = flats[n]
        z, y, x = np.unravel_index(flat, shape)
        key = (z // cz) * (ncy * ncx) + (y // cy) * ncx + (x // cx)
        order = np.argsort(key, kind="stable")
        key, z, y, x = key[order], z[order], y[order], x[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        ends = np.r_[starts[1:], len(key)]
        block = np.zeros(chunks, dtype=np.uint8)
        for s, e in zip(starts, ends):
            k = int(key[s])
            zi, yi, xi = k // (ncy * ncx), (k // ncx) % ncy, k % ncx
            block[:] = 0
            block[z[s:e] - zi * cz, y[s:e] - yi * cy, x[s:e] - xi * cx] = n + 1
            name = sep.join(str(v) for v in (n, zi, yi, xi))
            (arr_dir / name).write_bytes(comp.encode(block))

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(flats)))) as pool:
        list(pool.map(write_channel, range(len(flats))))


def _write_mip(path: Path, sample: dict) -> None:
    from PIL import Image

    from services.volume_pipeline import _label_color, to_display_rgb_from_channels

    raw = sample["raw"]
    shape = sample["shape"]
    rgb = to_display_rgb_from_channels(raw.max(axis=1))       # same stretch as the viewer
    ny, nx = shape[1], shape[2]
    lab = np.zeros((ny * nx, 3), dtype=np.uint8)
    for n, flat in enumerate(sample["flats"]):                # higher n wins, as in 3D
        lab[np.unique(flat % (ny * nx))] = _label_color((n + 1) + n * _GT_LABEL_STRIDE)
    Image.fromarray(np.concatenate([rgb, lab.reshape(ny, nx, 3)], axis=1)).save(path)


# ---------------------------------------------------------------- stats

_CROSS6 = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
                   dtype=np.int64)


def _opened_fg_flat(fg_flat: np.ndarray, shape) -> np.ndarray:
    """Sorted flat indices of gt_fg_rm_5 (PatchPerPix prep): foreground opened with ball(1).

    prepare_fisbe_for_ppp.fg_rm_mask uses skimage's opening (grey erosion, then dilation,
    mode="reflect"). Computed here on the sorted foreground voxel list instead of the dense
    volume: a voxel survives erosion when its 6 neighbours are foreground (a neighbour
    outside the volume reflects onto the voxel itself), and the opening is the union of the
    in-volume crosses around the survivors.
    """
    n = len(fg_flat)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    shp = np.asarray(shape, dtype=np.int64)
    coords = np.stack(np.unravel_index(fg_flat, tuple(shape)), axis=1)
    keep = np.ones(n, dtype=bool)
    for off in _CROSS6:
        nb = coords + off
        inside = np.all((nb >= 0) & (nb < shp), axis=1)
        nbf = np.ravel_multi_index(nb[inside].T, tuple(shape))
        pos = np.minimum(np.searchsorted(fg_flat, nbf), n - 1)
        hit = np.ones(n, dtype=bool)
        hit[inside] = fg_flat[pos] == nbf
        keep &= hit
    centres = coords[keep]
    if len(centres) == 0:
        return np.empty(0, dtype=np.int64)
    parts = [np.ravel_multi_index(centres.T, tuple(shape))]
    for off in _CROSS6:
        nb = centres + off
        inside = np.all((nb >= 0) & (nb < shp), axis=1)
        parts.append(np.ravel_multi_index(nb[inside].T, tuple(shape)))
    return np.unique(np.concatenate(parts))


def _in_sorted(values: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    if len(sorted_set) == 0:
        return np.zeros(len(values), dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_set, values), len(sorted_set) - 1)
    return sorted_set[pos] == values


def _raw_hist(raw: np.ndarray) -> list[list[int]]:
    """Voxel count per level 0..CLIPMAX and channel, in Z slabs (bincount upcasts)."""
    out = []
    for c in range(raw.shape[0]):
        h = np.zeros(CLIPMAX + 1, dtype=np.int64)
        for z in range(0, raw.shape[1], 32):
            h += np.bincount(raw[c, z:z + 32].ravel(), minlength=CLIPMAX + 1)[: CLIPMAX + 1]
        out.append(h.tolist())
    return out


def _summary(sample: dict, job: dict, gp, rp, npar) -> dict:
    shape = tuple(sample["shape"])
    n_vox = int(np.prod(shape))
    flats = sample["flats"]
    if flats:
        fg_flat, counts = np.unique(np.concatenate(flats), return_counts=True)
    else:
        fg_flat, counts = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    fg_vox = int(len(fg_flat))
    overlap_vox = int(np.count_nonzero(counts >= 2))
    opened = _opened_fg_flat(fg_flat, shape)
    opened_vox = int(len(opened))

    step = gp.resample_step
    instances = []
    for meta, flat in zip(sample["instances"], flats):
        branches = meta["branches"]
        kept = float(_in_sorted(flat, opened).mean()) if flat.size else 0.0
        instances.append({
            "label": meta["label"],
            "colour": meta["colour"],
            "level": meta["level"],
            "level_min": meta.get("level_min", meta["level"]),
            "level_max": meta.get("level_max", meta["level"]),
            "voxels": meta["voxels"],
            "kept_after_opening": round(kept, 4),
            "branches": len(branches),
            "max_order": max(b["order"] for b in branches),
            "root_radius": branches[0]["r_start"],
            "branchiness": meta.get("branchiness", 1.0),
            "start_kind": meta["start_kind"],
            "cable_length": round(sum(b["n_core"] for b in branches) * step, 1),
            "truncated_branches": sum(1 for b in branches if b["truncated"]),
        })

    hist = _raw_hist(sample["raw"])
    noise = sample["noise"]
    if noise:
        blobs = noise.get("blobs") or []
        noise = {
            "haze": noise.get("haze"),
            "blobs": {"count": len(blobs), "voxels": int(sum(b["voxels"] for b in blobs)),
                      "items": blobs},
            "confetti": noise.get("confetti"),
        }

    params = {"preset": job["preset"], "geometry": asdict(gp), "render": asdict(rp),
              "noise": asdict(npar)}
    return {
        "id": job["id"],
        "dataset": job["dataset"],
        "created": datetime.now().isoformat(timespec="seconds"),
        "seed": sample["base_seed"],
        "index": sample["index"],
        "sample_seed": sample["seed"],
        "shape": list(shape),
        "counts": sample["stats"],
        "volume": {
            "voxels": n_vox,
            "fg_voxels": fg_vox,
            "fg_fraction": fg_vox / n_vox,
            "overlap_voxels": overlap_vox,
            "overlap_fraction_of_fg": overlap_vox / fg_vox if fg_vox else 0.0,
            "fg_after_opening_voxels": opened_vox,
            "fg_kept_after_opening": opened_vox / fg_vox if fg_vox else 0.0,
        },
        "raw_hist": hist,
        "noise": noise,
        "instances": instances,
        "params": json.loads(json.dumps(params)),   # tuples -> lists
    }
