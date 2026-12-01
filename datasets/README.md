# datasets/

All data volumes for this repo, grouped by where they come from. Only this README is tracked in git
(`.gitignore`: `datasets/*`, `!datasets/README.md`). Created 2026-12-01 by moving everything out of
the old flat `fisbe/` dir, which is now only a compatibility shim (see the last section).

## Layout and conventions

```
datasets/
├── fisbe/       FISBe v1.0: real FlyLight LM with expert GT (Zenodo 10875063)
├── synthetic/   generated volumes with GT
├── flylight/    real FlyLight split-line MCFO images, no GT
└── derived/     rebuildable tool-formatted copies (nnU-Net, nnssl, BiaPy, PPP fg points)
```

- A dataset is `datasets/<category>/<name>/{train,val,test}/<sample>.zarr`, CZYX, arrays under
  `volumes/` (`raw`, plus `gt_instances` etc. when there is GT). Category is `fisbe`, `synthetic` or `flylight`.
- **`<name>` is unique across all categories.** Code refers to a dataset by its bare name
  (PPP `*_datasets` lists, web `namespaced_stem = <dataset>/<sample>`, prediction subdirs) and finds it
  by checking `datasets/{fisbe,synthetic,flylight}/<name>`:
  - bash: `source sbatch/datasets.sh; dir=$(dataset_dir himanshu_20x)` (fails unless exactly one match)
  - web server: `DATASETS_ROOT` + `DATASET_CATEGORIES` in `web/server/config.py`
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

## flylight/ (real split-line MCFO, no GT, test split only)

All built with `flylight-mcfo` (configs in `data_download_methods/configs/`, record in
[`md_guides/dataset/himanshu.md`](../md_guides/dataset/himanshu.md)). Every zarr has `raw` + float16
`raw_normalized`; `test/manifest.csv` lists the source images.

| Name | Volumes | Raw | Voxel size (x,y,z µm) | Lines / notes |
|---|---|---|---|---|
| `himanshu` | 20 | uint16, 63x native | 0.19, 0.19, 0.38 | old Himanshu list (46 GB); source of `himanshu_r044` |
| `himanshu_r044` | 20 | uint16 | 0.44 iso | `himanshu` resampled to FISBe spacing (7.2 GB) |
| `himanshu_20x` | 20 | uint16, 20x native | 0.52, 0.52, 1.0 | current Himanshu list (7.0 GB) |
| `himanshu_20x_2k` | 2000 | uint8 (`raw >> 4`), chunks (1,≤128,512,512) | 0.52, 0.52, 1.0 | first 2000 eLife adult lines, 1268 brain / 732 VNC (688 GB) |
| `mcfo20x_brain_1k` | 1000 | uint8, chunks (1,128,256,256) | 0.52, 0.52, 1.0 | SS lines outside the eLife CSV, brain (352 GB) |
| `mcfo20x_vnc_1k` | 1000 | as above | 0.52, 0.52, 1.0 | as above, VNC, disjoint from brain (265 GB) |

## derived/ (rebuildable)

| Dir | Contents | Built by / guide |
|---|---|---|
| `nnUNet_raw` | `Dataset501_FISBeCompletely` (from `completely`); `Dataset502/503_FISBeContact{R2,R3}` (images are relative links into 501); `infer_himanshu{,_20x,_r044}` (prediction inputs) | `sbatch/nnunet/nnunet_prep_sbatch.sh`, `nnunet_convert_infer_sbatch.sh`; [`md_guides/nnunet/nnunet_fisbe.md`](../md_guides/nnunet/nnunet_fisbe.md) |
| `nnUNet_preprocessed` | Dataset501, nnU-Net 2.8.1 | `nnunet_prep_sbatch.sh` |
| `nnUNet_preprocessed_ssl` | Dataset501/502, nnU-Net master (2.9 dev) | `sbatch/nnssl/nnssl_prep_sbatch.sh`, `nnssl_preprocess_contact_sbatch.sh` |
| `nnssl_raw`, `nnssl_preprocessed` | `Dataset601_FISBeCompletelyMAE`, `602_FISBeMAE20x`, `603_FISBeMAE20x12b` (image paths in JSON use `$nnssl_raw` / `$nnssl_preprocessed`) | `nnssl_work_folder/*_to_nnssl.py` via `sbatch/nnssl/`; [`md_guides/nnssl/nnssl_fisbe.md`](../md_guides/nnssl/nnssl_fisbe.md) |
| `biapy-no-aug-zarr` | `completely` as BiaPy ZYXC raw/label zarrs | `biapy_work_folder/biapy_prep_main.py` |
| `biapy-1k_v1_u8-zarr` | deleted synthetic `1k_v1_u8` in BiaPy format; `test_remaining*` link into `test/` | `sbatch/biapy/biapy_prep_1k_sbatch.sh`; [`md_guides/biapy/biapy_1k_v1_u8.md`](../md_guides/biapy/biapy_1k_v1_u8.md) |
| `fg_points` | PPP foreground-point CSVs per dataset (`simple_v2` → `/simple_v2/fg_points`) | `prepare_fg_points_csv.py` / synthetic generator |

Env defaults pointing here: `sbatch/nnunet/nnunet_common.sh` (`nnUNet_raw`, `nnUNet_preprocessed`),
`sbatch/nnssl/nnssl_common.sh` (`nnssl_raw`, `nnssl_preprocessed`, ...). Some files store old
`fisbe/...` paths as provenance only: nnssl `valid_imgs.json`, `dataset_info.source` and checkpoint `data.pkl`.
Nothing reads them at runtime.

## Legacy `fisbe/` and the PatchPerPix follow-up

`fisbe/` now contains only relative symlinks into `datasets/` (`fisbe/completely -> ../datasets/fisbe/completely`,
`fisbe/sqf/simple_v2_src -> ../../datasets/synthetic/simple_v2/sqf`, ...) plus `COMPAT_README.md`. It keeps old
paths working for:

- **PatchPerPix** (on hold). Its code was not updated: `sbatch/ppp/`, `PatchPerPix-novabro/experiments/`
  and the setup01 TOMLs still treat `fisbe/` as one root holding `<name>/{train,val,test}`.
- jobs submitted before 2026-12-01, whose batch scripts are frozen copies (e.g. nnU-Net decode-eval array 25332838).
- old records (`metrics/ppp_summaries/*/config.toml`, logs, historical guides).

**Never write new data under `fisbe/`.** When PPP resumes, do this **before** regenerating any PPP data:

1. Resolve dataset names through `datasets/{fisbe,synthetic,flylight}/<name>` in place of
   `join(fisbe_root, name, split)`: `sbatch/ppp/ppp_datasets.py`, `PatchPerPix-novabro/experiments/run_ppp.py`,
   `setups/setup01/{predict_no_gp,val_ckpts}.py`, `flylight/prepare_*.py`.
2. Fix the fg-points naming: `prepare_fg_points_csv.py:80` names the CSV dir after the first path
   component, `train.py:984,1053` reads it by the leaf name. Put CSVs in `datasets/derived/fg_points/<name>`.
3. Use `dataset_dir` (`sbatch/datasets.sh`) at the one-level `$FISBE_PARENT/<ds>` sites in `sbatch/ppp/`
   (`ppp_job.sh`, `val_ckpts_sbatch.sh`, `prep/*`). PPP shards go to `<dataset>/sqf/` instead of `fisbe/sqf/<ds>`.
4. Rewrite the absolute TOML paths: `fisbe_root`, `fg_csv_folder`, `train/val/test_data` in
   `setups/setup01/configs/{base,presets,archive}/`. `configs/data/datasets_test_synthetic.toml` names a
   dataset `synthetic` that came from the removed lm2lineage/mcfo_sim install (2026-12-01) and does not exist;
   drop that overlay.
5. Update `PatchPerPix-novabro/CODEBASE.md`, then commit + push the submodule and bump the gitlink.
6. Grep for live `fisbe/` references (only records may remain), confirm no queued job still uses
   one, then `rm -r fisbe/`.
