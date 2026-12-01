#!/usr/bin/env python3
"""Option 1 (2026-11-29): curated 20x MAE set, nnssl Dataset603_FISBeMAE20x12b.

Same 500 himanshu_20x_2k volumes and the same train/val subjects as Dataset602 (MAE run 2), but the 20x data is
re-decoded from the source .h5j (one H.265 stream per channel) at full 12-bit precision instead of the stored
uint8 `raw >> 4`. Each channel is written as uint16 <vol>_c<k>.nii.gz at its NATIVE spacing (x, y, z from the zarr
attrs, e.g. 0.52, 0.52, 1.0 um); resampling to 0.44 um isotropic happens in nnssl preprocessing (the job sets the
plan's `median` configuration to spacing 0.44 with linear interpolation, matching himanshu_r044's order=1).
FISBe completely train+val (69 images, 0.44 um, uint16) is referenced from Dataset601 as before.

Sanity check per volume: (decoded >> 4) clipped to 255 must equal the stored uint8 `volumes/raw` (same decoder).

Writes
  $nnssl_raw/<dataset>/imagesTr/<vol>_c<k>.nii.gz          (1500 images, uint16, native spacing)
  $nnssl_raw/<dataset>/pretrain_data.json                  (datasets fisbe_completely + himanshu_20x_2k_12bit)
  $nnssl_preprocessed/<dataset>/splits_final.json          (Dataset602's subjects, renamed to this collection)
Runs in env/nnssl.ext3 (needs PyAV + h5py, installed 2026-11-29).
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flylight-mcfo" / "src"))
from flylight_mcfo.h5j import read_h5j  # noqa: E402

from nnssl.data.raw_dataset import AssociatedMasks, Collection, Dataset, Image, Session, Subject  # noqa: E402

SUB_FISBE = "fisbe_completely"
SUB_20X = "himanshu_20x_2k_12bit"


def convert_one(job):
    name, zroot, downloads, out_dir, overwrite = job
    zpath = Path(zroot) / f"{name}.zarr"
    attrs = json.load(open(zpath / ".zattrs"))
    outs = [Path(out_dir) / f"{name}_c{k}.nii.gz" for k in range(3)]
    if not overwrite and all(o.is_file() for o in outs):
        return name, [str(o) for o in outs], attrs, "exists"
    raw, kinds, vox, _ = read_h5j(Path(downloads) / attrs["source_s3_key"])
    assert raw.shape[0] == 3, f"{name}: expected 3 signal channels, got {raw.shape} ({kinds})"
    stored = zarr.open(str(zpath / "volumes" / "raw"), mode="r")
    assert tuple(stored.shape) == tuple(raw.shape), f"{name}: decoded {raw.shape} != stored {stored.shape}"
    shift = int(attrs.get("raw_u8_shift", 4))
    for k in range(3):  # same decoder as the stored uint8 copy -> exact match expected
        z = raw.shape[1] // 2
        assert np.array_equal(np.minimum(raw[k, z] >> shift, 255).astype(np.uint8), stored[k, z]), \
            f"{name} c{k}: re-decoded data does not match stored uint8 raw"
    vs = [float(v) for v in attrs["voxel_size_um"]]  # (x, y, z)
    for k, o in enumerate(outs):
        img = sitk.GetImageFromArray(raw[k])          # (Z, Y, X) uint16
        img.SetSpacing(vs)
        tmp = str(o).replace(".nii.gz", ".partial.nii.gz")
        sitk.WriteImage(img, tmp, useCompression=True)
        os.replace(tmp, o)
    return name, [str(o) for o in outs], attrs, f"{raw.shape} max {int(raw.max())}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", default=None, help="default: $nnssl_raw/Dataset602_FISBeMAE20x/selected_20x_volumes.tsv")
    p.add_argument("--zarr-root", default="datasets/flylight/himanshu_20x_2k/test")
    p.add_argument("--downloads", default="downloads")
    p.add_argument("--fisbe-dataset", default="Dataset601_FISBeCompletelyMAE")
    p.add_argument("--ref-splits", default=None, help="default: $nnssl_preprocessed/Dataset602_FISBeMAE20x/splits_final.json")
    p.add_argument("--dataset", default="Dataset603_FISBeMAE20x12b")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    raw_root, pp_root = os.environ["nnssl_raw"], os.environ["nnssl_preprocessed"]
    sel_path = a.selection or f"{raw_root}/Dataset602_FISBeMAE20x/selected_20x_volumes.tsv"
    ref_splits = a.ref_splits or f"{pp_root}/Dataset602_FISBeMAE20x/splits_final.json"
    rows = list(csv.DictReader(open(sel_path), delimiter="\t"))
    names = sorted(r["name"] for r in rows)
    split = {r["name"]: r["split"] for r in rows}
    out_dir = Path(raw_root) / a.dataset
    img_dir = out_dir / "imagesTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    index = int(a.dataset[len("Dataset"):len("Dataset") + 3])
    print(f"{len(names)} volumes from {sel_path} ({sum(v == 'val' for v in split.values())} val)", flush=True)

    jobs = [(n, a.zarr_root, a.downloads, str(img_dir), a.overwrite) for n in names]
    done = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (name, outs, attrs, msg) in enumerate(ex.map(convert_one, jobs), 1):
            done[name] = (outs, attrs)
            if i <= 3 or i % 25 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)

    fisbe = Collection.from_dict(json.load(open(Path(raw_root) / a.fisbe_dataset / "pretrain_data.json")))
    coll = Collection(collection_index=index, collection_name=a.dataset)
    coll.datasets[SUB_FISBE] = fisbe.datasets[SUB_FISBE]
    ds = Dataset(dataset_index=SUB_20X,
                 name="himanshu_20x_2k subset re-decoded at 12 bit (native grid; resampled to 0.44 um in preprocessing)",
                 dataset_info={"selection": sel_path, "source": "h5j re-decode, uint16"})
    for n in names:
        outs, attrs = done[n]
        sess = Session(session_id="ses-DEFAULT", images=[
            Image(name=Path(f).name, image_path=os.path.abspath(f), modality=f"MCFO20x_c{k}",
                  image_info={"channel": k, "area": attrs.get("area"), "voxel_size_um_xyz": attrs["voxel_size_um"]},
                  associated_masks=AssociatedMasks())
            for k, f in enumerate(outs)])
        ds.subjects[n] = Subject(subject_id=n, sessions={"ses-DEFAULT": sess},
                                 subject_info={"area": attrs.get("area"), "split": split[n]})
    coll.datasets[SUB_20X] = ds
    with open(out_dir / "pretrain_data.json", "w") as f:
        json.dump(coll.to_dict(relative_paths=True), f, indent=2, sort_keys=True)

    # Same subjects as Dataset602, renamed: <collection>__<sub-dataset>__<subject>
    ref = json.load(open(ref_splits))
    def rename(sid):
        _, sub, subj = sid.split("__", 2)
        return f"{a.dataset}__{SUB_20X if sub == 'himanshu_20x_2k' else sub}__{subj}"
    splits = {k: [rename(s) for s in v] for k, v in ref.items()}
    pp_dir = Path(pp_root) / a.dataset
    pp_dir.mkdir(parents=True, exist_ok=True)
    with open(pp_dir / "splits_final.json", "w") as f:
        json.dump(splits, f, indent=2)
    print(f"{a.dataset}: {len(splits['train'])} train / {len(splits['val'])} val subjects; "
          f"{3 * len(names)} 20x images + 69 FISBe images", flush=True)


if __name__ == "__main__":
    main()
