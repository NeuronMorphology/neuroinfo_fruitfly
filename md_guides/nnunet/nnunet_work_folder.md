# `nnunet_work_folder/`: what each file does

`nnunet_work_folder/` holds our code around a **stock nnU-Net v2**. We do not fork nnU-Net. Everything we add is
one of these:

- a script that converts data into nnU-Net's format
- a trainer that nnU-Net loads through `nnUNet_extTrainer`
- a post-processing step that turns nnU-Net's region probabilities into FISBe instances and scores them

The experiment record (method, jobs, results, gotchas) is [`nnunet_fisbe.md`](nnunet_fisbe.md). This page only
explains the folder. The nnssl MAE work reuses most of this folder; see
[`../nnssl/nnssl_work_folder.md`](../nnssl/nnssl_work_folder.md).

## Where it sits in the pipeline

```text
datasets/fisbe/completely/{train,val,test}/*.zarr
   │  fisbe_to_nnunet.py               (region labels neuron/contact/overlap, 0.44 µm sidecars, split)
   ▼
datasets/derived/nnUNet_raw/Dataset50x_*/          ──►  nnUNetv2_plan_and_preprocess / nnUNetv2_train
                                                         (trainer from trainers/nnUNetTrainer_ckpt10.py)
datasets/flylight/<set>/test/*.zarr  (no GT)                 │
   │  zarr_to_nnunet_infer.py                               ▼
   ▼                                                 <case>.npz  probabilities [p_neuron, p_contact, p_overlap]
datasets/derived/nnUNet_raw/infer_<set>/imagesTs ──► nnUNetv2_predict --save_probabilities
                                                             │
                                                             ▼  decode_instances.py   (cc | contact mode)
                                                   <case>.zarr  volumes/pred_instance  (uint32 instance labels)
                                                             │
                                                             ▼  score_fisbe.py        (evalinstseg, same as PPP)
                                                   eval_rm<rm>/fisbe_summary_rm<rm>.csv
                                                             │
                                                             ▼  collect_scores.py     (rank the val grid)
                                                   val_tune/ranking_rm<rm>.csv
```

`make_oracle_npz.py`, `gt_oracle.py` and `compare_npz.py` are check tools. They are not in the main path.

## Files

| File | Role | Env (overlay → conda env) | Called by |
|---|---|---|---|
| `fisbe_to_nnunet.py` | FISBe zarr → nnU-Net raw dataset (images, region labels, `dataset.json`, `splits_final.json`) | `nnssl.ext3` → `nnssl` | `sbatch/nnunet/nnunet_prep_sbatch.sh`, `sbatch/nnssl/nnssl_prep_contact_sbatch.sh` |
| `zarr_to_nnunet_infer.py` | Any zarr without GT → nnU-Net prediction input folder | `nnssl.ext3` → `nnssl` | `sbatch/nnunet/nnunet_convert_infer_sbatch.sh` |
| `trainers/nnUNetTrainer_ckpt10.py` | Stock `nnUNetTrainer` that saves a checkpoint every 10 epochs instead of 50 | `nnssl.ext3` (nnU-Net master) | `nnUNet_extTrainer`, set in `sbatch/nnunet/nnunet_common.sh` |
| `decode_instances.py` | Region probabilities `.npz` → instance label zarr | `evaluate.ext3` → `evalinstseg` | `sbatch/nnunet/nnunet_decode_eval_sbatch.sh` |
| `score_fisbe.py` | FISBe metrics of an instance folder (the same evalinstseg call as PPP `-d evaluate`) | `evaluate.ext3` → `evalinstseg` | `sbatch/nnunet/nnunet_decode_eval_sbatch.sh` |
| `val_tune_grid.txt` | Decode settings for the val grid (14 rows), one array task per row | — | `GRID=` of `nnunet_decode_eval_sbatch.sh` |
| `val_tune_grid_contact.txt` | Decode settings for the wide-contact runs (12 rows, `final` checkpoint only) | — | same, for Dataset502 / Fix A+B runs |
| `collect_scores.py` | Ranks the settings under `val_tune/` by MEAN S (stdlib only) | any Python 3 | run by hand after the grid |
| `make_oracle_npz.py` | Converted labels → fake 0/1 probability `.npz` (the decode ceiling) | `nnssl.ext3` or `evaluate.ext3` | `nnssl_prep_contact_sbatch.sh`, by hand |
| `gt_oracle.py` | FISBe GT → collapsed single-label-map oracle zarr and/or 0/1 region `.npz` (GT score ceilings, any split) | `evaluate.ext3` → `evalinstseg` | `sbatch/nnunet/nnunet_gt_oracle_sbatch.sh` |
| `compare_npz.py` | Compares two prediction folders voxel by voxel (e.g. v2.8.1 vs master) | `evaluate.ext3` | by hand |

All scripts are run **from the repo root** (default paths are repo-relative) and inside a container (see the root
`CLAUDE.md`). `sbatch/nnunet/nnunet_common.sh` defines the `nnunet_exec` and `eval_exec` wrappers. It also exports
`nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results`, and sets `nnUNet_extTrainer=<repo>/nnunet_work_folder/trainers`.

---

### `fisbe_to_nnunet.py`: training dataset

Reads `datasets/fisbe/completely/{train,val,test}/*.zarr` and writes a Tiff3DIO dataset:

| Output | Content |
|---|---|
| `imagesTr/<case>_000{0,1,2}.tif` + `<case>.json` | the 3 MCFO channels of `volumes/raw` (uint16, zlib); train + val cases |
| `labelsTr/<case>.tif` + `<case>.json` | uint8 region labels (below) |
| `imagesTs/…` | test images, prediction only (nnU-Net never trains on them) |
| `dataset.json` | `labels` with nested regions, `regions_class_order [1,2,3]`, `Tiff3DIO`, non-reserved channel names (→ per-image z-score) |
| `splits_final.json` | `[{"train": …, "val": …}]` = FISBe split → fold 0 (18 train / 5 val) |
| `conversion_label_counts.json` | voxel counts bg / neuron / contact / overlap per case |

Labels are built from `volumes/gt_instances`, one instance at a time to keep memory bounded. `gt_fg_rm_5` is not
used, because its opening erases thin neurites.

| value | meaning | nnU-Net region |
|---|---|---|
| 0 | background | — |
| 1 | neuron: in ≥ 1 instance | neuron = {1,2,3} |
| 2 | contact: neuron voxel within `--contact-radius` r (26-dilation × r) of a *different* instance | contact = {2,3} |
| 3 | overlap: in ≥ 2 instances | overlap = {3} |

Options:
- `--contact-radius r`: r = 1 gives Dataset501 (default). r = 2 / 3 gives Dataset502 / 503 (Fix B, wider and more
  learnable contact band).
- `--link-images-from <raw dataset dir>`: a labels-only dataset that symlinks the images of another dataset
  (how 502/503 share 501's images).
- `--crop Z Y X`: smoke tests only. Centres the crop on a multi-instance voxel.
- `--cases a,b`, `--test ''` (skip test), `--overwrite`.

Every image and label folder gets a `{"spacing": [0.44, 0.44, 0.44]}` sidecar. Without one, Tiff3DIO assumes
spacing 1 and nnU-Net resamples each axis by 2.27×. The sidecar is written last, so it also marks a case as
done: a rerun skips finished cases. The script ends with pre-flight checks: every case has all of its files and a
sidecar, label values are within {0..3}, and label shape equals image shape.

### `zarr_to_nnunet_infer.py`: prediction input for data without GT

Same image format as above, but no labels, `dataset.json` or split. It is for the FlyLight / Himanshu sets. The
spacing is either fixed (`--spacing Z Y X`, e.g. `0.44 0.44 0.44` for `himanshu_r044`) or read per case from a zarr
attribute (`--spacing-attr voxel_size_um`, stored X Y Z and reversed here). nnU-Net resamples to the model grid
internally and writes probabilities back on the input grid, so native 20x / 63x volumes need no separate
resampling. It writes one channel at a time, with BigTIFF above 2 GiB (63x volumes reach 1.8 Gvox per channel).
Output convention: `datasets/derived/nnUNet_raw/infer_<set>/imagesTs`.

### `trainers/nnUNetTrainer_ckpt10.py`

The stock trainer (1000 epochs × 250 iterations, SGD + poly, DC+BCE on regions, deep supervision) with only
`save_every = 10`. With chained jobs that resume with `--c`, a wall-time kill then loses at most 10 epochs. Use it
as `-tr nnUNetTrainer_ckpt10`.

Keep this folder free of modules that need nnssl-only or newer nnU-Net imports: nnU-Net imports **every** module in
the `nnUNet_extTrainer` folder. The MAE fine-tune trainers therefore live in
`nnssl_work_folder/nnunet_trainers/`.

### `decode_instances.py`: probabilities → instances

Input: `<npz-dir>/<case>.npz`, key `probabilities` = `[p_neuron, p_contact, p_overlap]` (ZYX). These come from
`nnUNetv2_train --npz` (`validation_final/`, `validation_best/`) or `nnUNetv2_predict --save_probabilities`.
Output: `<out>/<case>.zarr/volumes/pred_instance` (uint32, zarr v2, (128, 512, 512) chunks to save files). The
decode parameters go into the zarr attrs and `decode_params.json`.

| Mode | Algorithm | Parameters |
|---|---|---|
| `cc` | 26-connected components of `p_neuron > t_fg` | `--t-fg` |
| `contact` | fg = `p_neuron > t_fg`. Remove contact voxels (`p_contact > t_c`), label the 26-connected **cores**, drop cores below `min_core` voxels, then flood each fg component that has ≥ 2 cores from its cores (geodesic nearest core: watershed on a flat image). A component with ≤ 1 core stays one instance. | `--t-fg --t-c --min-core` |

Connectivity is 26 everywhere: 6-connectivity shatters 1–3-voxel neurites. With `--gt-dir`, the script asserts
that the prediction has the same ZYX shape as GT (evalinstseg would silently centre-crop on a mismatch). The
overlap channel is not used yet. Tests: `tests/nnunet/test_decode_instances.py`.

### `score_fisbe.py`: FISBe metrics

Makes the same `evalinstseg.evaluate_file` call as PatchPerPix's `-d evaluate` (clDice localisation, greedy
assignment, false-label evaluation, FM / FS thresholds 0.1 / 0.05), so the nnU-Net, PPP and BiaPy numbers are
comparable. Predictions can be `.zarr`, `.hdf` or `.tif`. `--rm` drops small labels before scoring: 1500 = PPP's
best run, 800 = PPP `--app flylight`, 500 = BiaPy. Writes `<out-dir>/fisbe_summary_rm<rm>.csv` with one row per
volume and two aggregates:

- **MEAN**: mean of the per-volume metrics (what the `*_status.md` files report for PPP).
- **POOLED**: FISBe's official instance-pooled aggregate (`evalinstseg.summarize`).

Columns: `S` (avg F1-coverage score, the headline), `avF1`, `C` (GT skeleton coverage), `clDiceTP`, `tp`, `FS`, `FM`,
`nPred`, `nGT`.

### Val tuning: `val_tune_grid*.txt` + `collect_scores.py`

The grid line format is `<name> <ckpt: final|best> <mode: cc|contact> <t_fg> <t_c> <min_core>`. Comment and blank
lines are skipped, and array task *i* runs the *i*-th remaining line. Names encode the setting, e.g.
`final_ct_f04_c05_m100` = final checkpoint, contact, t_fg 0.4, t_c 0.5, min_core 100. The protocol: run every row
on the 5 val volumes at rm1500, rank by MEAN S with `collect_scores.py metrics/nnunet/<EXP>/val_tune`, freeze the
top setting, then decode test once with it.

### Check tools

- **`make_oracle_npz.py`** turns `labelsTr/<case>.tif` into 0/1 probabilities. Decoding and scoring these gives the
  **upper bound** of a decode mode on perfect predictions (r = 1 val: `cc` S 0.689, `contact` S 0.865), and tests
  decode → score before any model exists. Outputs go under `metrics/nnunet/oracle*/`.
- **`gt_oracle.py`** builds oracles straight from `volumes/gt_instances`, so test works too (no `labelsTr`): `--flat-out` collapses the GT to one label per voxel (shared voxels go to the smallest instance), the ceiling of any single-label-map method; `--npz-out --contact-radius r` writes the `build_label` targets as 0/1 probabilities (same as `make_oracle_npz.py`). `sbatch/nnunet/nnunet_gt_oracle_sbatch.sh` scores the GT itself, `flat`, `r1_cc`, `r1_contact` and `r2_contact` per sample on val + test → `metrics/oracle/<split>/<variant>/`, ranked in `metrics/oracle/<split>/ranking_rm<rm>.csv`. Tests: `tests/nnunet/test_gt_oracle.py`.
- **`compare_npz.py`** reports max / mean absolute difference and the share of voxels that flip at thresholds
  (default 0.3, 0.5) between two `.npz` folders. It was used to show that master reproduces the v2.8.1 predictions
  for the same checkpoint.

## Outputs and naming

| What | Where |
|---|---|
| Raw datasets | `datasets/derived/nnUNet_raw/Dataset501_FISBeCompletely`, `Dataset502_FISBeContactR2`, `Dataset503_FISBeContactR3`, `infer_<set>/` |
| Preprocessed | `datasets/derived/nnUNet_preprocessed_ssl/` (the only copy since the 2.8.1 retirement) |
| Trained models | `metrics/nnunet/nnUNet_results_master/…` (master), `metrics/nnunet/nnUNet_results/…` (2.8.1 history) |
| Decode / score per experiment | `metrics/nnunet/<EXP>/{val_tune,test,<set>}/<setting>/{pred/<case>.zarr, eval_rm<rm>/}`, `nnunet_out_<ckpt>/` for test probabilities |

The web viewer reads `metrics/nnunet/<EXP>/…/pred` through `web-viewer/server/services/nnunet_loader.py`. A new
experiment folder appears there without any code change.
