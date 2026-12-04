#!/usr/bin/env python3
"""Build the nnssl MAE pre-training dataset from FISBe *completely* train+val (no labels, no test).

Source: the nnU-Net raw images of Dataset501 (datasets/derived/nnUNet_raw/Dataset501_FISBeCompletely/imagesTr,
<case>_000{0,1,2}.tif = the 3 MCFO channels, uint16, ZYX, 0.44 um isotropic per <case>.json).
imagesTr holds exactly the 18 train + 5 val cases; test cases live in imagesTs and are never read.

nnssl trainers are single-channel ("each image is its own entity"), so every channel becomes its own image:
23 cases x 3 channels = 69 images. nnssl only accepts .nii/.nii.gz/.nrrd (its path rewrite raises on .tif),
so each channel is rewritten as <case>_c<k>.nii.gz with spacing 0.44 (array axis order kept: SimpleITK
writes the ZYX array and nnssl's reader returns the same ZYX array).

Writes
  $nnssl_raw/<dataset>/imagesTr/<case>_c<k>.nii.gz
  $nnssl_raw/<dataset>/pretrain_data.json           (nnssl Collection: 1 dataset, 1 subject per case)
  $nnssl_preprocessed/<dataset>/splits_final.json   (FISBe fold-0 split by subject: 18 train / 5 val;
                                                     nnssl's own default would put 0 subjects in val)
Run inside env/nnssl.ext3 with nnssl_raw / nnssl_preprocessed set (see sbatch/nnssl/nnssl_prep_sbatch.sh).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tifffile

from nnssl.data.raw_dataset import AssociatedMasks, Collection, Dataset, Image, Session, Subject

N_CHANNELS = 3
SUB_DATASET = "fisbe_completely"


def convert_one(job):
    src, dst, spacing, overwrite = job
    if Path(dst).is_file() and not overwrite:
        return dst, "exists"
    arr = tifffile.imread(src)
    assert arr.ndim == 3, f"{src}: expected a 3D ZYX volume, got shape {arr.shape}"
    img = sitk.GetImageFromArray(arr)          # array ZYX -> sitk size XYZ
    img.SetSpacing([float(s) for s in spacing[::-1]])
    tmp = dst.replace(".nii.gz", ".partial.nii.gz")
    sitk.WriteImage(img, tmp, useCompression=True)
    os.replace(tmp, dst)
    return dst, f"{arr.shape} {arr.dtype}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default="datasets/derived/nnUNet_raw/Dataset501_FISBeCompletely/imagesTr")
    p.add_argument("--splits", default="datasets/derived/nnUNet_preprocessed_ssl/Dataset501_FISBeCompletely/splits_final.json",
                   help="nnU-Net splits_final.json; fold --fold gives the train/val subjects")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--dataset", default="Dataset601_FISBeCompletelyMAE")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    raw_root, pp_root = os.environ["nnssl_raw"], os.environ["nnssl_preprocessed"]
    out_dir = Path(raw_root) / a.dataset
    img_dir = out_dir / "imagesTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    index = int(a.dataset[len("Dataset"):len("Dataset") + 3])

    split = json.load(open(a.splits))[a.fold]
    train, val = sorted(split["train"]), sorted(split["val"])
    assert not set(train) & set(val), "train/val overlap in splits file"
    cases = train + val
    on_disk = sorted({f.name[:-len("_0000.tif")] for f in Path(a.images).glob("*_0000.tif")})
    assert on_disk == sorted(cases), f"imagesTr cases != split train+val:\n{set(on_disk) ^ set(cases)}"

    jobs, collection = [], Collection(collection_index=index, collection_name=a.dataset)
    ds = Dataset(dataset_index=SUB_DATASET, name="FISBe completely train+val (MCFO, 0.44 um iso)",
                 dataset_info={"source": str(Path(a.images).resolve()), "split_fold": a.fold})
    for case in cases:
        spacing = json.load(open(Path(a.images) / f"{case}.json"))["spacing"]
        assert np.allclose(spacing, [0.44] * 3), f"{case}: unexpected spacing {spacing}"
        sess = Session(session_id="ses-DEFAULT", images=[])
        for k in range(N_CHANNELS):
            src = str(Path(a.images) / f"{case}_{k:04d}.tif")
            dst = os.path.abspath(img_dir / f"{case}_c{k}.nii.gz")  # abspath, not resolve(): keep the $nnssl_raw prefix
            jobs.append((src, dst, spacing, a.overwrite))
            sess.images.append(Image(name=f"{case}_c{k}.nii.gz", image_path=dst, modality=f"MCFO_c{k}",
                                     image_info={"channel": k, "split": "train" if case in train else "val"},
                                     associated_masks=AssociatedMasks()))
        ds.subjects[case] = Subject(subject_id=case, sessions={"ses-DEFAULT": sess},
                                    subject_info={"split": "train" if case in train else "val"})
    collection.datasets[SUB_DATASET] = ds

    with ProcessPoolExecutor(a.workers) as ex:
        for dst, msg in ex.map(convert_one, jobs):
            print(f"{Path(dst).name}: {msg}", flush=True)

    with open(out_dir / "pretrain_data.json", "w") as f:
        json.dump(collection.to_dict(relative_paths=True), f, indent=2, sort_keys=True)

    # Subject ids as nnssl builds them: IndependentImage.get_unique_subject_id()
    sid = lambda c: f"{a.dataset}__{SUB_DATASET}__{c}"
    pp_dir = Path(pp_root) / a.dataset
    pp_dir.mkdir(parents=True, exist_ok=True)
    with open(pp_dir / "splits_final.json", "w") as f:
        json.dump({"train": [sid(c) for c in train], "val": [sid(c) for c in val]}, f, indent=2)

    n_img = sum(len(s.images) for subj in ds.subjects.values() for s in subj.sessions.values())
    print(f"{a.dataset}: {len(cases)} subjects ({len(train)} train / {len(val)} val), {n_img} images")
    print(f"wrote {out_dir / 'pretrain_data.json'} and {pp_dir / 'splits_final.json'}")


if __name__ == "__main__":
    main()
