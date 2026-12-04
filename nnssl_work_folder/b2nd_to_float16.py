#!/usr/bin/env python3
"""Re-store a preprocessed nnssl configuration as float16 without re-running preprocessing (2026-12-03).

nnssl writes z-scored float32 .b2nd arrays. Their low mantissa bits are noise that ZSTD cannot compress, so
Dataset603 `median` takes 1.3 TB. float16 keeps a relative precision of 2^-11 (max error ~1.6 raw 12-bit counts, at
the brightest voxels only) at 0.44x the size on Dataset603; numbers in md_guides/nnssl/nnssl_work_folder.md.

Reads   $nnssl_preprocessed/<dataset>/<plans>.json, configuration <config>
        $nnssl_preprocessed/<dataset>/pretrain_data__<config>.json   (the image list nnssl_train uses)
        <config's folder>/**/<image>.b2nd + .pkl
Writes  $nnssl_preprocessed/<dataset>/<plans>_<new-config>/**/<image>.b2nd + .pkl   (float16; .pkl unchanged)
        configuration <new-config> in <plans>.json = <config> + its own data_identifier + storage_dtype "float16"
        $nnssl_preprocessed/<dataset>/pretrain_data__<new-config>.json            (paths re-pointed)

Each output is exactly what `nnssl_preprocess -c <new-config>` writes with the fork's storage_dtype: the float32
array through `cast_for_storage`, saved by `nnSSLDatasetBlosc2.save_case` with the chunks/blocks that
`comp_blosc2_params` gives a 2-byte dtype. Each file is written under a `.tmp` name, read back and compared
bit for bit with the float16 cast, then renamed, so a rerun skips finished images. The plans entry and
pretrain_data json are written last, and only when every image converted, so nnssl_train never sees a partial set.
The float32 folder is left in place. Runs in env/nnssl.ext3: sbatch/nnssl/nnssl_f16_convert_sbatch.sh.
"""
import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PATCH = (160, 160, 160)   # what default_preprocessor passes to comp_blosc2_params


def add_config(plans: dict, config: str, new_config: str, storage_dtype: str = "float16") -> dict:
    """Return a copy of `plans` with configuration `new_config` = `config` + data_identifier + storage_dtype."""
    confs = plans["configurations"]
    if config not in confs:
        raise KeyError(f"configuration {config!r} not in plans ({sorted(confs)})")
    new = copy.deepcopy(confs[config])
    new["data_identifier"] = f"{plans['plans_name']}_{new_config}"
    new["storage_dtype"] = storage_dtype
    if new_config in confs and confs[new_config] != new:
        raise ValueError(f"configuration {new_config!r} already exists and differs: {confs[new_config]} vs {new}")
    out = copy.deepcopy(plans)
    out["configurations"][new_config] = new
    return out


def iter_images(pretrain: dict):
    """Yield every image dict of an nnssl Collection dict (datasets -> subjects -> sessions -> images)."""
    for ds in pretrain["datasets"].values():
        for subject in ds["subjects"].values():
            for session in subject["sessions"].values():
                yield from session["images"]


def repoint_pretrain(pretrain: dict, old_ident: str, new_ident: str) -> dict:
    """Copy of a pretrain_data__<config>.json dict with each image_path moved from folder old_ident to new_ident."""
    out = copy.deepcopy(pretrain)
    for img in iter_images(out):
        p = img["image_path"]
        if p.count(f"/{old_ident}/") != 1:
            raise ValueError(f"image_path does not contain /{old_ident}/ exactly once: {p}")
        img["image_path"] = p.replace(f"/{old_ident}/", f"/{new_ident}/")
    return out


def resolve(path: str, pp_root: str) -> str:
    return path.replace("$nnssl_preprocessed", pp_root)


def is_done(dst: str, src_shape) -> bool:
    import blosc2

    if not (os.path.isfile(dst + ".b2nd") and os.path.isfile(dst + ".pkl")):
        return False
    try:
        a = blosc2.open(urlpath=dst + ".b2nd", mode="r")
    except Exception:
        return False
    return a.dtype == np.float16 and tuple(a.shape) == tuple(src_shape)


def convert_one(job):
    """(src, dst, overwrite) truncated paths -> result dict. Float32 .b2nd -> float16 .b2nd, .pkl copied."""
    import blosc2
    from batchgenerators.utilities.file_and_folder_operations import load_pickle

    from nnssl.data.dataloading.dataset import nnSSLDatasetBlosc2
    from nnssl.preprocessing.preprocessors.default_preprocessor import cast_for_storage

    src, dst, overwrite = job
    t0 = time.time()
    src_arr = blosc2.open(urlpath=src + ".b2nd", mode="r")
    res = {"name": os.path.basename(src), "shape": list(src_arr.shape), "src_bytes": os.path.getsize(src + ".b2nd")}
    if src_arr.dtype != np.float32:
        raise TypeError(f"{src}.b2nd is {src_arr.dtype}, expected float32")
    if not overwrite and is_done(dst, src_arr.shape):
        return {**res, "status": "skip", "dst_bytes": os.path.getsize(dst + ".b2nd"), "amax": None,
                "sec": time.time() - t0}

    x = src_arr[:]
    props = load_pickle(src + ".pkl")
    h = cast_for_storage(x, "float16")   # raises if |x| > 65504
    amax = float(np.max(np.abs(x)))
    del x
    blocks, chunks = nnSSLDatasetBlosc2.comp_blosc2_params(h.shape, PATCH, h.itemsize)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = dst + ".tmp"
    for ext in (".b2nd", ".pkl"):
        if os.path.exists(tmp + ext):
            os.remove(tmp + ext)
    nnSSLDatasetBlosc2.save_case(h, None, None, props, tmp, tmp + "_anon", tmp + "_anat", chunks=chunks, blocks=blocks)
    back = blosc2.open(urlpath=tmp + ".b2nd", mode="r")
    if back.dtype != np.float16 or tuple(back.shape) != h.shape:
        raise RuntimeError(f"{tmp}.b2nd is {back.dtype} {back.shape}, expected float16 {h.shape}")
    for z in range(0, h.shape[1], 64):   # bit-exact read-back, in slabs to keep memory per worker down
        if not np.array_equal(back[:, z:z + 64].view(np.uint16), h[:, z:z + 64].view(np.uint16)):
            raise RuntimeError(f"{tmp}.b2nd read back differs from the float16 cast at z >= {z}")
    del back
    os.replace(tmp + ".b2nd", dst + ".b2nd")
    os.replace(tmp + ".pkl", dst + ".pkl")
    return {**res, "status": "done", "dst_bytes": os.path.getsize(dst + ".b2nd"), "amax": amax,
            "sec": time.time() - t0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="Dataset603_FISBeMAE20x12b")
    p.add_argument("--plans", default="nnsslPlans")
    p.add_argument("--config", default="median")
    p.add_argument("--new-config", default=None, help="default: <config>_f16")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="convert only the first N images (trial; writes no json)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    new_config = a.new_config or f"{a.config}_f16"

    pp_root = os.environ["nnssl_preprocessed"]
    ds_dir = Path(pp_root) / a.dataset
    plans_file = ds_dir / f"{a.plans}.json"
    plans = json.load(open(plans_file))
    new_plans = add_config(plans, a.config, new_config)
    old_ident = plans["configurations"][a.config]["data_identifier"]
    new_ident = new_plans["configurations"][new_config]["data_identifier"]
    pretrain = json.load(open(ds_dir / f"pretrain_data__{a.config}.json"))
    new_pretrain = repoint_pretrain(pretrain, old_ident, new_ident)

    jobs = []
    for old, new in zip(iter_images(pretrain), iter_images(new_pretrain)):
        src, dst = resolve(old["image_path"], pp_root), resolve(new["image_path"], pp_root)
        if not (os.path.isfile(src + ".b2nd") and os.path.isfile(src + ".pkl")):
            raise FileNotFoundError(f"{src}.b2nd/.pkl missing")
        jobs.append((src, dst, a.overwrite))
    n_glob = sum(1 for _ in (ds_dir / old_ident).rglob("*.b2nd"))
    print(f"{a.dataset}: {a.config} ({old_ident}) -> {new_config} ({new_ident}); {len(jobs)} images in "
          f"pretrain_data__{a.config}.json, {n_glob} .b2nd files on disk; {a.workers} workers")
    if n_glob != len(jobs):
        print(f"WARNING: {n_glob - len(jobs)} .b2nd files on disk are not in the json (not converted)")
    jobs.sort(key=lambda j: -os.path.getsize(j[0] + ".b2nd"))   # largest first: better load balance
    if a.limit:
        jobs = jobs[-a.limit:]   # the smallest ones, for a quick trial

    t0, results = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(convert_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())   # any failure stops the run before the json is written
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)}  {el / 60:.1f} min  ETA {el / i * (len(jobs) - i) / 60:.1f} min", flush=True)

    src_b = sum(r["src_bytes"] for r in results)
    dst_b = sum(r["dst_bytes"] for r in results)
    amaxes = [r["amax"] for r in results if r["amax"] is not None]
    n_skip = sum(r["status"] == "skip" for r in results)
    print(f"converted {len(results) - n_skip}, skipped (already done) {n_skip}; float32 {src_b / 1e9:.1f} GB -> "
          f"float16 {dst_b / 1e9:.1f} GB ({dst_b / src_b:.3f}x); max |z| {max(amaxes) if amaxes else float('nan'):.1f}"
          f"; {(time.time() - t0) / 60:.1f} min")
    slow = sorted(results, key=lambda r: -r["sec"])[:3]
    print("slowest:", ", ".join(f"{r['name']} {r['shape']} {r['sec']:.0f} s" for r in slow))

    if a.limit:
        print(f"--limit {a.limit}: trial only, {plans_file.name} and pretrain_data__{new_config}.json not written")
        return
    for path, obj in ((plans_file, new_plans), (ds_dir / f"pretrain_data__{new_config}.json", new_pretrain)):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=4)
        os.replace(tmp, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
