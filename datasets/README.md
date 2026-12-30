# datasets/

All data volumes for this repo, grouped by where they come from. Only this README is tracked in git
(`.gitignore`: `datasets/*`, `!datasets/README.md`). Created 2026-12-01 by moving everything out of
the old flat `fisbe/` dir (removed 2026-12-03, see the last section).

## Layout and conventions

```
datasets/
├── fisbe/       FISBe v1.0: real FlyLight LM with expert GT (Zenodo 10875063)
├── synthetic/   generated volumes with GT
├── flylight/    real FlyLight MCFO images (split + Gen1 GAL4 lines), no GT
└── derived/     rebuildable tool-formatted copies (nnU-Net, nnssl, BiaPy, PPP fg points)
```

- A dataset is `datasets/<category>/<name>/{train,val,test}/<sample>.zarr`, CZYX, arrays under
  `volumes/` (`raw`, plus `gt_instances` etc. when there is GT). Category is `fisbe`, `synthetic` or `flylight`.
- **`<name>` is unique across all categories.** Code refers to a dataset by its bare name
  (PPP `*_datasets` lists, web `namespaced_stem = <dataset>/<sample>`, prediction subdirs) and finds it
  by checking `datasets/{fisbe,synthetic,flylight}/<name>`:
  - bash: `source sbatch/datasets.sh; dir=$(dataset_dir mcfo20x_5k)` (fails unless exactly one match)
  - web server: `DATASETS_ROOT` + `DATASET_CATEGORIES` in `web-viewer/server/config.py`
- A dataset stored as SquashFS keeps its parts in `<dataset>/sqf/part_*.sqf` and lists their absolute
  paths in `<dataset>/source_sqf.txt`; jobs mount every listed part (`--overlay <part>:ro`). Splits that
  live only inside the image (e.g. `simple_v2/train`) are symlinks to the mount point (`/simple_v2/...`)
  and dangle on the host. That is expected.
- `derived/` holds nothing that cannot be rebuilt from a source dataset plus a script in this repo.
- Symlinks inside a dataset must be **relative**, so a dataset can be moved as a whole.
- New datasets: write to `datasets/<category>/<name>` directly (flylight-mcfo `convert.out`,
  `generate_simple_sbatch.sh` `DS_DIR`, ...), then press **Refresh** in the web viewer sidebar.

## fisbe/ (FISBe v1.0, real, GT)

| Name | Splits (train/val/test) | Raw | Notes |
|---|---|---|---|
| `completely` | 18 / 5 / 7 | uint16, 3 ch, chunks (3,64,64,64), 0.44 µm iso | fully labelled; PPP prep added `gt_instances_rm_5`, `gt_numinst`, `gt_fg_rm_5` |
| `partly` | 43 / 12 / 16 | as above | partly labelled; `train_ppp.tar`, `val_ppp.tar` are PPP staging tars |
| `mips` | `completely/`, `partly/` × split | PNG | Zenodo MIPs (raw \| GT side by side), used by the web viewer |

Files: `Readme.md` (Zenodo dataset readme), `sample_list_per_split.txt` (split manifest, mirrored at
`evaluate-instance-segmentation/assets/`), `dim_neurons_val_and_test_sets.json`, `fisbe_v1.0_partly.zip`
(14.4 GB original archive). Download: `sbatch data_download_methods/fisbe.sh`.

## synthetic/ (generated, GT)

| Name | Splits | Raw | Storage | Built by / guide |
|---|---|---|---|---|
| `simple_v2` | 50000 / 100 / 100 | uint8 0–15, 3 ch, 400×600×600, 0.44 µm nominal | `sqf/` 20 parts, 141 GB; mounts at `/simple_v2` (train, meta, fg points inside); val/test zarr skeletons on disk | `synthetic/simple_tubes` `--preset simple_v2` via `sbatch/ppp/prep/simple/generate_simple_sbatch.sh`; [`md_guides/dataset/simple_v2_generation.md`](../md_guides/dataset/simple_v2_generation.md) |

Older synthetic sets (`simple_v1`, `1k_v1*`, `swc2img_1k_v1`, `synth_vh*`) were deleted or archived;
their names stay reserved (PPP `KNOWN_DATASETS`, web legacy split records).

## flylight/ (real FlyLight MCFO, no GT, test split only)

Clean slate 2026-12-04 (MAE pretraining): every earlier set (`himanshu`, `himanshu_20x`, `himanshu_r044`,
`himanshu_20x_2k`, `mcfo20x_brain_1k`, `mcfo20x_vnc_1k`) was deleted; their names stay reserved (old configs in
`data_download_methods/configs/`, record in [`md_guides/dataset/himanshu.md`](../md_guides/dataset/himanshu.md)).

The current sets are built with `flylight-mcfo` (one config each in `data_download_methods/configs/`, receipts in
`data_download_methods/receipts/`), record in
[`md_guides/dataset/flylight_mae_sets.md`](../md_guides/dataset/flylight_mae_sets.md). Every zarr has `volumes/raw`
**uint8** `min(raw >> 4, 255)`, 3 channels, chunks (128, 512, 512) and **no** `raw_normalized`; `test/manifest.csv`
lists the source images. **No image is in two sets**; brain/VNC are 50/50 and lines are taken round-robin.

| Name | Volumes | Lines | Objective | Voxel size (x,y,z µm) |
|---|---|---|---|---|
| `mcfo20x_elife_2k` | 2000 | eLife 98405 Adult lines | 20x | native (0.52, 0.52, 1.0 mostly) |
| `mcfo40x_5k` | 5000 | not in the eLife table: Gen1 GAL4 R/VT (only 40x MCFO source) | 40x | 0.44 iso (native) |
| `mcfo20x_5k` | 5000 | not in the eLife table: split SS/MB/SL/LH/OL + Gen1 R/VT | 20x | native |
| `mcfo20x_r044_5k` | 5000 | as `mcfo20x_5k`, matched by line and area (other flies) | 20x | resampled to 0.44 iso |

## derived/ (rebuildable)

Emptied 2026-12-04 (MAE clean slate): the nnU-Net (`Dataset501–503`, `infer_*`), nnssl (`Dataset601–604`), BiaPy and
`fg_points` copies were deleted. Rebuild what a job needs with its prep script:

| Dir | Contents | Built by / guide |
|---|---|---|
| `nnUNet_raw` | `Dataset501_FISBeCompletely` (from `completely`); `Dataset502/503_FISBeContact{R2,R3}` (images are relative links into 501); `infer_<set>` (prediction inputs) | `sbatch/nnunet/nnunet_prep_sbatch.sh`, `nnunet_convert_infer_sbatch.sh`; [`md_guides/nnunet/nnunet_fisbe.md`](../md_guides/nnunet/nnunet_fisbe.md) |
| `nnUNet_preprocessed_ssl` | nnU-Net master (2.9 dev) preprocessed data | `sbatch/nnunet/nnunet_prep_sbatch.sh` (501), `sbatch/nnssl/nnssl_preprocess_contact_sbatch.sh` (502) |
| `nnssl_raw`, `nnssl_preprocessed` | MAE pretraining sets (image paths in JSON use `$nnssl_raw` / `$nnssl_preprocessed`) | `nnssl_work_folder/*_to_nnssl.py` via `sbatch/nnssl/`; [`md_guides/nnssl/nnssl_fisbe.md`](../md_guides/nnssl/nnssl_fisbe.md) |
| `biapy-*` | BiaPy ZYXC raw/label zarrs | `biapy_work_folder/biapy_prep_main.py` |
| `fg_points` | PPP foreground-point CSVs, `fg_points/<name>/<stem>.csv` (`simple_v2`'s are inside its sqf at `/simple_v2/fg_points`) | `sbatch/ppp/prep/prepare_fg_points_sbatch.sh` (`prepare_fg_points_csv.py`) / synthetic generator |

Env defaults pointing here: `sbatch/nnunet/nnunet_common.sh` (`nnUNet_raw`, `nnUNet_preprocessed` → `nnUNet_preprocessed_ssl`),
`sbatch/nnssl/nnssl_common.sh` (`nnssl_raw`, `nnssl_preprocessed`, ...). Some files store old
`fisbe/...` paths as provenance only: nnssl `valid_imgs.json`, `dataset_info.source` and checkpoint `data.pkl`.
Nothing reads them at runtime.

## PatchPerPix on `datasets/` (legacy `fisbe/` removed)

Since 2026-12-03 PatchPerPix resolves datasets here like everything else:

- Python: `PatchPerPix-novabro/experiments/flylight/dataset_paths.py` (`find_dataset_dir`, `datasets_root`),
  used by `run_ppp.py`, `setup01/{predict_no_gp,val_ckpts}.py`, `flylight/prepare_*.py` and
  `sbatch/ppp/ppp_datasets.py`. Configs set `[data] datasets_root` (default `<repo>/datasets`) plus
  `train/val/test_datasets` names; the CLI override is `run_ppp.py --datasets-root`.
- bash: `sbatch/ppp/` jobs (`ppp_job.sh`, `val_ckpts_sbatch.sh`, `prep/*`) use `dataset_dir`.
- PPP-packed shards (`pack_ppp_sqf_sbatch.sh`) go to `<dataset>/sqf/ppp/batch_*.sqf` (kept apart from a
  dataset's own source parts in `<dataset>/sqf/`); stage tars are `<dataset>/{train,val}_ppp.tar`, and
  `STAGE_DATA=1` extracts them to `$SLURM_TMPDIR/ppp_data/<category>/<dataset>/`.
- fg-point CSVs: `datasets/derived/fg_points/<name>/<stem>.csv` (`prepare_fg_points_csv.py --splits <name>/<split>`).
- Old experiment configs that still say `fisbe_root = <repo>/fisbe` are mapped to `<repo>/datasets` at load time.

`fisbe/` (the 2026-12-01 symlink shim) was deleted on 2026-12-03. Only records still mention `fisbe/...` paths
(`metrics/ppp_summaries/*/config.toml`, logs, `md_guides/ppp/historical/`, `sbatch/ppp/dsexp/dsexp_e2_after_merge.sh`).
Never recreate it; write data under `datasets/<category>/<name>`.
