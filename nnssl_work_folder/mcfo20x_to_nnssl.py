#!/usr/bin/env python3
"""Build nnssl Dataset602: FISBe completely train+val (69 images, from Dataset601) + 500 himanshu_20x_2k volumes.

User decisions 2026-11-23: native 20x grid (no resampling; nnssl config `noresample`), 500 of the 2000
himanshu_20x_2k volumes, keep the 69 FISBe completely train+val images, 4-GPU MAE.

20x source: datasets/flylight/himanshu_20x_2k/test/<vol>.zarr, `volumes/raw` uint8 (raw >> 4), shape (3, Z, Y, X), unaligned,
`.zattrs` voxel_size_um = [x, y, z] (0.52, 0.52, 1.0 typically) and area Brain/VNC. Selection: random.Random(seed)
sample stratified by area, proportional to the pool (1268 brain / 732 VNC -> 317 / 183 of 500).
Each channel -> <vol>_c<k>.nii.gz (SimpleITK writes the ZYX array; spacing set as (x, y, z)).
--exclude drops near-blank volumes (2026-11-23: SS65692-20210122_20_E1 VNC, u8 max 2/4/10, channel 1 crops to
~8x12x6 voxels and breaks nnssl's blosc2 write); each is replaced by a same-area draw with seed+1.

The FISBe images are referenced in place (Dataset601's nii.gz files, spacing 0.44 iso); their subject split carries
over (5 FISBe val subjects stay val). Additionally --val-20x 20x volumes are held out as val. No test data anywhere.

Writes
  $nnssl_raw/<dataset>/imagesTr/<vol>_c<k>.nii.gz
  $nnssl_raw/<dataset>/pretrain_data.json        (Collection with datasets fisbe_completely + himanshu_20x_2k)
  $nnssl_raw/<dataset>/selected_20x_volumes.tsv  (the 500 picks: name, area, split, shape, voxel size)
  $nnssl_preprocessed/<dataset>/splits_final.json
Run inside env/nnssl.ext3 (nnssl, zarr 2, SimpleITK) with nnssl_raw / nnssl_preprocessed set.
"""
import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import SimpleITK as sitk
import zarr

from nnssl.data.raw_dataset import AssociatedMasks, Collection, Dataset, Image, Session, Subject

SUB_20X = "himanshu_20x_2k"
SUB_FISBE = "fisbe_completely"


def read_meta(zpath):
    attrs = json.load(open(Path(zpath) / ".zattrs"))
    shape = json.load(open(Path(zpath) / "volumes" / "raw" / ".zarray"))["shape"]
    return {"area": attrs["area"], "voxel_size_um": attrs["voxel_size_um"], "shape": shape}


def convert_one(job):
    zpath, out_dir, name, vs_xyz, overwrite = job
    raw = zarr.open(str(Path(zpath) / "volumes" / "raw"), mode="r")
    assert raw.ndim == 4 and raw.shape[0] == 3, f"{zpath}: expected (3, Z, Y, X), got {raw.shape}"
    outs = []
    for k in range(raw.shape[0]):
        dst = Path(out_dir) / f"{name}_c{k}.nii.gz"
        outs.append(str(dst))
        if dst.is_file() and not overwrite:
            continue
        img = sitk.GetImageFromArray(raw[k])      # (Z, Y, X) uint8
        img.SetSpacing([float(v) for v in vs_xyz])  # (x, y, z)
        tmp = str(dst).replace(".nii.gz", ".partial.nii.gz")
        sitk.WriteImage(img, tmp, useCompression=True)
        os.replace(tmp, dst)
    return name, outs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="datasets/flylight/himanshu_20x_2k/test")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-20x", type=int, default=10, help="20x volumes held out for the MAE val loss")
    p.add_argument("--fisbe-dataset", default="Dataset601_FISBeCompletelyMAE")
    p.add_argument("--dataset", default="Dataset602_FISBeMAE20x")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="20x volumes to drop (e.g. near-blank); each is replaced by a same-area volume drawn with seed+1, "
                        "so all other picks stay unchanged")
    a = p.parse_args()

    raw_root, pp_root = os.environ["nnssl_raw"], os.environ["nnssl_preprocessed"]
    out_dir = Path(raw_root) / a.dataset
    img_dir = out_dir / "imagesTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    index = int(a.dataset[len("Dataset"):len("Dataset") + 3])

    # ---- 20x selection (stratified by area, deterministic) ----
    pool = sorted(Path(a.src).glob("*.zarr"))
    meta = {z.name[: -len(".zarr")]: read_meta(z) for z in pool}
    by_area = {}
    for name in sorted(meta):
        by_area.setdefault(meta[name]["area"], []).append(name)
    rng = random.Random(a.seed)
    picks = []
    areas = sorted(by_area)
    quotas = {ar: round(a.n * len(by_area[ar]) / len(meta)) for ar in areas}
    quotas[areas[-1]] = a.n - sum(quotas[ar] for ar in areas[:-1])
    for ar in areas:
        picks += rng.sample(by_area[ar], quotas[ar])
    picks.sort()
    val20 = set(rng.sample(picks, a.val_20x))
    excl = set(a.exclude)
    if excl & set(picks):
        rng2 = random.Random(a.seed + 1)
        for bad in sorted(excl & set(picks)):
            ar = meta[bad]["area"]
            repl = rng2.choice([c for c in by_area[ar] if c not in picks and c not in excl])
            picks[picks.index(bad)] = repl
            if bad in val20:
                val20.discard(bad)
                val20.add(repl)
            print(f"excluded {bad} ({ar}) -> replaced by {repl}")
        picks.sort()
    print(f"pool {len(meta)} ({ {ar: len(v) for ar, v in by_area.items()} }) -> picked {len(picks)} {quotas}, "
          f"{len(val20)} as val")

    jobs = [(str(Path(a.src) / f"{n}.zarr"), str(img_dir), n, meta[n]["voxel_size_um"], a.overwrite) for n in picks]
    done = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (name, outs) in enumerate(ex.map(convert_one, jobs), 1):
            done[name] = outs
            if i % 25 == 0 or i == len(jobs):
                print(f"converted {i}/{len(jobs)}", flush=True)

    # ---- collection: FISBe (from Dataset601, paths reused) + 20x ----
    fisbe_json = json.load(open(Path(raw_root) / a.fisbe_dataset / "pretrain_data.json"))
    fisbe_coll = Collection.from_dict(fisbe_json)
    coll = Collection(collection_index=index, collection_name=a.dataset)
    coll.datasets[SUB_FISBE] = fisbe_coll.datasets[SUB_FISBE]
    ds = Dataset(dataset_index=SUB_20X, name="himanshu_20x_2k subset (20x MCFO, native grid, unaligned)",
                 dataset_info={"source": str(Path(a.src).resolve()), "n": a.n, "seed": a.seed,
                               "excluded": sorted(excl)})
    for name in picks:
        m = meta[name]
        split = "val" if name in val20 else "train"
        sess = Session(session_id="ses-DEFAULT", images=[
            Image(name=Path(f).name, image_path=os.path.abspath(f), modality=f"MCFO20x_c{k}",
                  image_info={"channel": k, "area": m["area"], "voxel_size_um_xyz": m["voxel_size_um"]},
                  associated_masks=AssociatedMasks())
            for k, f in enumerate(done[name])])
        ds.subjects[name] = Subject(subject_id=name, sessions={"ses-DEFAULT": sess},
                                    subject_info={"area": m["area"], "split": split})
    coll.datasets[SUB_20X] = ds
    with open(out_dir / "pretrain_data.json", "w") as f:
        json.dump(coll.to_dict(relative_paths=True), f, indent=2, sort_keys=True)

    with open(out_dir / "selected_20x_volumes.tsv", "w") as f:
        f.write("name\tarea\tsplit\tshape_czyx\tvoxel_size_um_xyz\n")
        for name in picks:
            m = meta[name]
            f.write(f"{name}\t{m['area']}\t{'val' if name in val20 else 'train'}\t{m['shape']}\t{m['voxel_size_um']}\n")

    # ---- split by subject id (collection__dataset__subject) ----
    sid = lambda d, s: f"{a.dataset}__{d}__{s}"
    fisbe_split = {s.subject_id: (s.subject_info or {}).get("split", "train")
                   for s in coll.datasets[SUB_FISBE].subjects.values()}
    train = [sid(SUB_FISBE, s) for s, sp in sorted(fisbe_split.items()) if sp == "train"]
    val = [sid(SUB_FISBE, s) for s, sp in sorted(fisbe_split.items()) if sp == "val"]
    train += [sid(SUB_20X, n) for n in picks if n not in val20]
    val += [sid(SUB_20X, n) for n in picks if n in val20]
    pp_dir = Path(pp_root) / a.dataset
    pp_dir.mkdir(parents=True, exist_ok=True)
    with open(pp_dir / "splits_final.json", "w") as f:
        json.dump({"train": train, "val": val}, f, indent=2)

    n_img = sum(len(se.images) for d in coll.datasets.values() for su in d.subjects.values()
                for se in su.sessions.values())
    print(f"{a.dataset}: {len(train)} train / {len(val)} val subjects, {n_img} images "
          f"({len(fisbe_split)} FISBe subjects + {len(picks)} 20x volumes)")


if __name__ == "__main__":
    main()
