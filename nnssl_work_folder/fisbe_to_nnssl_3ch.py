#!/usr/bin/env python3
"""3-channel pilot (2026-12-03): nnssl Dataset604_FISBeCompletelyMAE3ch from Dataset601's raw images.

Dataset601 splits each FISBe case into 3 single-channel images (nnssl trainers are single-channel). Here every case
is ONE image whose 3 MCFO channels are read together: the Image entry names the case, `image_path` is its channel-0
file and `image_info["channel_paths"]` lists the 3 channel files. Our nnssl fork's preprocess_and_save reads that
list with SimpleITKIO.read_images, which stacks the files to (3, Z, Y, X) (a single 4D NIfTI is NOT used: nnssl's
reader returns a wrong 2-value spacing for it). No new raw files: the 69 Dataset601 .nii.gz are referenced.

Same 23 cases and the same train/val subjects as Dataset601 (its splits_final.json, renamed to this collection).
The plan's per-channel lists (normalization_schemes, use_mask_for_norm) must be extended to 3 entries after
nnssl_plan_experiment; sbatch/nnssl/nnssl_prep3ch_sbatch.sh does that.

Writes
  $nnssl_raw/<dataset>/pretrain_data.json            (1 dataset, 23 subjects, 1 image per subject)
  $nnssl_preprocessed/<dataset>/splits_final.json    (Dataset601's subjects: 18 train / 5 val)
Run inside env/nnssl.ext3 with nnssl_raw / nnssl_preprocessed set.
"""
import argparse
import json
import os
from pathlib import Path

from nnssl.data.raw_dataset import AssociatedMasks, Collection, Dataset, Image, Session, Subject

N_CHANNELS = 3
SUB_DATASET = "fisbe_completely"


def raw_relative(path: str, raw_root: str) -> str:
    """Absolute path under $nnssl_raw -> '$nnssl_raw/...' (the form nnssl stores in pretrain_data.json)."""
    path, raw_root = os.path.abspath(path), os.path.abspath(raw_root)
    return "$nnssl_raw" + path[len(raw_root):] if path.startswith(raw_root + os.sep) else path


def subject_case(subject_id: str) -> str:
    """'Dataset601_X__fisbe_completely__<case>' -> '<case>'."""
    return subject_id.split("__")[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="Dataset601_FISBeCompletelyMAE",
                   help="single-channel nnssl dataset whose raw <case>_c<k>.nii.gz and split are reused")
    p.add_argument("--dataset", default="Dataset604_FISBeCompletelyMAE3ch")
    a = p.parse_args()

    raw_root, pp_root = os.environ["nnssl_raw"], os.environ["nnssl_preprocessed"]
    src_imgs = Path(raw_root) / a.source / "imagesTr"
    split = json.load(open(Path(pp_root) / a.source / "splits_final.json"))
    train, val = sorted(map(subject_case, split["train"])), sorted(map(subject_case, split["val"]))
    assert train and val and not set(train) & set(val), "bad source split"
    src_pretrain = json.load(open(Path(raw_root) / a.source / "pretrain_data.json"))
    src_cases = sorted(src_pretrain["datasets"][SUB_DATASET]["subjects"])
    assert src_cases == sorted(train + val), f"source subjects != split:\n{set(src_cases) ^ set(train + val)}"

    index = int(a.dataset[len("Dataset"):len("Dataset") + 3])
    collection = Collection(collection_index=index, collection_name=a.dataset)
    ds = Dataset(dataset_index=SUB_DATASET, name="FISBe completely train+val (MCFO, 0.44 um iso), 3 channels per image",
                 dataset_info={"source": f"$nnssl_raw/{a.source}", "channels": N_CHANNELS})
    for case in train + val:
        chans = [src_imgs / f"{case}_c{k}.nii.gz" for k in range(N_CHANNELS)]
        missing = [str(c) for c in chans if not c.is_file()]
        assert not missing, f"{case}: missing channel files {missing}"
        sp = "train" if case in train else "val"
        img = Image(name=f"{case}.nii.gz", image_path=os.path.abspath(chans[0]), modality="MCFO_3ch",
                    image_info={"channel_paths": [raw_relative(str(c), raw_root) for c in chans], "split": sp},
                    associated_masks=AssociatedMasks())
        ds.subjects[case] = Subject(subject_id=case, subject_info={"split": sp},
                                    sessions={"ses-DEFAULT": Session(session_id="ses-DEFAULT", images=[img])})
    collection.datasets[SUB_DATASET] = ds

    out_dir = Path(raw_root) / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pretrain_data.json", "w") as f:
        json.dump(collection.to_dict(relative_paths=True), f, indent=2, sort_keys=True)

    # Subject ids as nnssl builds them: IndependentImage.get_unique_subject_id()
    sid = lambda c: f"{a.dataset}__{SUB_DATASET}__{c}"
    pp_dir = Path(pp_root) / a.dataset
    pp_dir.mkdir(parents=True, exist_ok=True)
    with open(pp_dir / "splits_final.json", "w") as f:
        json.dump({"train": [sid(c) for c in train], "val": [sid(c) for c in val]}, f, indent=2)

    print(f"{a.dataset}: {len(train) + len(val)} subjects ({len(train)} train / {len(val)} val), "
          f"1 image x {N_CHANNELS} channels each, from {a.source}")
    print(f"wrote {out_dir / 'pretrain_data.json'} and {pp_dir / 'splits_final.json'}")


if __name__ == "__main__":
    main()
