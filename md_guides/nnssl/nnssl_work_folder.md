# `nnssl_work_folder/`: what each file does

`nnssl_work_folder/` holds our code for **MAE pre-training with nnssl, then fine-tuning in nnU-Net**:

- converters that turn FISBe and FlyLight 20x volumes into nnssl pre-training datasets
- a script that checks MAE reconstructions
- the nnU-Net trainers that load MAE weights

The MAE trainers themselves are **not** here. nnssl only finds trainers inside its own package, so they are committed
in the fork: `nnssl-novabro/src/nnssl/training/nnsslTrainer/masked_image_modeling/FISBeMAETrainer.py` (submodule,
branch `fisbe-mae`).

The experiment record (method, runs, results, gotchas) is [`nnssl_fisbe.md`](nnssl_fisbe.md). Everything after
fine-tuning (decode, score, val grid) is the nnU-Net baseline's code in `nnunet_work_folder/`; see
[`../nnunet/nnunet_work_folder.md`](../nnunet/nnunet_work_folder.md).

## Where it sits in the pipeline

```text
Dataset501 nnU-Net raw images (imagesTr = 18 train + 5 val; test never read)
   │  fisbe_to_nnssl.py                → Dataset601_FISBeCompletelyMAE   (69 images, 0.44 µm)
himanshu_20x_2k zarr (uint8 raw>>4)
   │  mcfo20x_to_nnssl.py              → Dataset602_FISBeMAE20x          (601 + 500 volumes, native 20x grid)
himanshu_20x_2k source .h5j (12 bit)
   │  mcfo20x_12bit_to_nnssl.py        → Dataset603_FISBeMAE20x12b       (601 + same 500 volumes, uint16)
Dataset601 raw images (no new files)
   │  fisbe_to_nnssl_3ch.py            → Dataset604_FISBeCompletelyMAE3ch (23 images x 3 channels, 3-channel pilot)
   ▼
datasets/derived/nnssl_raw/<ds>/{imagesTr/*.nii.gz, pretrain_data.json}
datasets/derived/nnssl_preprocessed/<ds>/splits_final.json
   │  nnssl_plan_and_preprocess  →  nnssl_train  (FISBeMAE*Trainer, in the nnssl fork)
   ▼
MAE checkpoint_final.pth  ──► mae_recon_check.py   (is the MAE learning neurites, or only background?)
   │
   │  nnUNetv2_plan_like_dynamic + nnUNetv2_train_pretrained
   │  (trainer from nnunet_trainers/FISBeFinetuneTrainer.py)
   ▼
nnU-Net region model (Dataset501 / 502)  ──►  nnunet_work_folder/ decode + score, as for the baseline
```

## Files

| File | Role | Called by |
|---|---|---|
| `fisbe_to_nnssl.py` | FISBe completely train+val → nnssl **Dataset601** | `sbatch/nnssl/nnssl_prep_sbatch.sh` |
| `mcfo20x_to_nnssl.py` | Dataset601 + 500 `himanshu_20x_2k` volumes (stored uint8) → **Dataset602** | `sbatch/nnssl/nnssl_prep20x_sbatch.sh` |
| `mcfo20x_12bit_to_nnssl.py` | Same subjects as 602, re-decoded from `.h5j` at 12 bit → **Dataset603** ("Option 1", curated) | `sbatch/nnssl/nnssl_prep20x12b_sbatch.sh` |
| `fisbe_to_nnssl_3ch.py` | Dataset601's 69 channel files regrouped as 23 **3-channel** images → **Dataset604** (pilot, 2026-12-03) | `sbatch/nnssl/nnssl_prep3ch_sbatch.sh` |
| `b2nd_to_float16.py` | Copies a preprocessed configuration to **float16** without re-running preprocessing (Dataset603 `median` → `median_f16`, about half the disk) | `sbatch/nnssl/nnssl_f16_convert_sbatch.sh`; check `nnssl_f16_check_sbatch.sh` |
| `mae_recon_check.py` | Masks val crops like the MAE trainer, reconstructs, reports MSE against predicting 0, writes MIP PNGs (1 or 3 channels, read from the checkpoint; RGB PNGs for 3) | `nnssl_smoke_sbatch.sh`, `nnssl_pretrain_sbatch.sh` (after training) |
| `nnunet_trainers/FISBeFinetuneTrainer.py` | nnU-Net fine-tune trainers (`FISBeFT*`) that load the MAE encoder | `nnUNet_extTrainer`, set in `sbatch/nnssl/nnssl_common.sh`; used by `nnssl_finetune_sbatch.sh` |

Everything runs in **`env/nnssl.ext3`** (conda env at `/ext3/miniforge3/envs/nnssl`: Python 3.12, torch 2.8.0,
nnssl and nnU-Net master installed editable) through `nnssl_exec` from `sbatch/nnssl/nnssl_common.sh`. That script
also sets `nnssl_raw`, `nnssl_preprocessed` and `nnssl_results`, the nnU-Net paths (pointing at
`nnUNet_preprocessed_ssl`), and `nnUNet_extTrainer=<repo>/nnssl_work_folder/nnunet_trainers`. Run all scripts from
the repo root. Tests: `tests/nnssl/` (import smoke for the converters; `test_three_channel.py` for the 3-channel
fork patches, loss and helpers; runs only in the nnssl overlay).

---

### Common facts about the converters

- **nnssl is single-channel.** Each MCFO channel becomes its own image, `<case>_c<k>.nii.gz`, so one volume gives
  3 images. All 3 channels of a case belong to one **subject**, so a split never separates them. Exception:
  Dataset604 (below) reads the 3 files of a case as one 3-channel image.
- **nnssl only reads `.nii/.nii.gz/.nrrd`.** Its path rewrite raises on `.tif`. SimpleITK writes the ZYX array with
  spacing set as (x, y, z). Files are written to `.partial.nii.gz` and renamed, so an interrupted run leaves no
  half-written image, and a rerun skips finished ones unless `--overwrite` is given.
- Each converter writes an nnssl `Collection` to `$nnssl_raw/<ds>/pretrain_data.json` (paths relative to
  `$nnssl_raw`) and its **own** `$nnssl_preprocessed/<ds>/splits_final.json`. nnssl's default would put
  `int(n_subjects / 100)` = 0 subjects in val. Subject ids are `<collection>__<sub-dataset>__<subject>`.
- **No test data is ever used for pre-training.** FISBe test volumes stay in nnU-Net's `imagesTs` and are never read.
- Pre-processing (not in this folder) must use `-c noresample` (601/602) or a `median` config pinned to 0.44 µm
  (603). nnssl's default `onemmiso` would shrink 0.44 µm data 2.27× per axis.
- Pre-processing writes z-scored **float32** `.b2nd` by default. A plan configuration with `"storage_dtype": "float16"`
  (fork patch, 2026-12-03) writes float16 instead; the data loaders still return float32 batches. See
  `b2nd_to_float16.py` below.

### `fisbe_to_nnssl.py` → Dataset601_FISBeCompletelyMAE

Reads `datasets/derived/nnUNet_raw/Dataset501_FISBeCompletely/imagesTr/<case>_000{0,1,2}.tif` (+ `<case>.json`
spacing, asserted 0.44 iso). Takes the split from nnU-Net's `splits_final.json` (`--splits`, `--fold 0`) and asserts
that `imagesTr` holds exactly train + val. Output: 23 subjects (18 train / 5 val) = 69 images, sub-dataset
`fisbe_completely`.

### `fisbe_to_nnssl_3ch.py` → Dataset604_FISBeCompletelyMAE3ch

3-channel pilot (2026-12-03). Writes only `pretrain_data.json` and `splits_final.json`: one image per FISBe case,
`image_path` = its Dataset601 `_c0` file and `image_info.channel_paths` = the 3 Dataset601 channel files
(`$nnssl_raw/...`). Same 23 subjects and split as Dataset601. Needs three nnssl-fork patches, all no-ops for
single-channel data: `preprocess_and_save` reads `channel_paths` with `SimpleITKIO.read_images` (stacks to
(3, Z, Y, X)); `normalize_arr` uses the one shared nonzero mask for every channel (stock: IndexError for c ≥ 1); the
trainer `FISBeMAE3chTrainer` sets 3 input/output channels and uses `MAEMSELossAllChannels` (stock MAE loss would be
3× too large). The plan's `normalization_schemes` / `use_mask_for_norm` are extended to 3 entries by
`nnssl_prep3ch_sbatch.sh` (the planner writes 1). A single 4D NIfTI is not an option: nnssl's reader returns a
2-value spacing for it.

### `mcfo20x_to_nnssl.py` → Dataset602_FISBeMAE20x

Adds FlyLight 20x volumes to the 69 FISBe images. The FISBe images are **referenced** from Dataset601's
`pretrain_data.json`, not copied, and their split carries over.

- Source: `datasets/flylight/himanshu_20x_2k/test/<vol>.zarr`, `volumes/raw` uint8 (= 12-bit `>> 4`), shape
  (3, Z, Y, X), native spacing from the `voxel_size_um` attr (≈ 0.52 × 0.52 × 1.0 µm), `area` Brain/VNC.
- Selection: `--n 500`, stratified by area in proportion to the pool (317 brain / 183 VNC), `random.Random(--seed 0)`.
  `--val-20x 10` of them are held out for the MAE val loss.
- `--exclude <vol>…` drops near-blank volumes (they break nnssl's blosc2 write). Each one is replaced by a same-area
  draw with seed + 1, so the other picks do not change. Run 2 excluded `SS65692-20210122_20_E1`.
- Also writes `selected_20x_volumes.tsv` (name, area, split, shape, voxel size). Dataset603 reuses this list.

### `mcfo20x_12bit_to_nnssl.py` → Dataset603_FISBeMAE20x12b

The same 500 volumes and the same subject split as 602 (read from 602's TSV and `splits_final.json`, with subject
ids renamed to the new collection). The 20x data is **re-decoded from the source `.h5j`** at full 12-bit precision
with `flylight_mcfo.h5j.read_h5j` (imported from the `flylight-mcfo/` submodule; needs PyAV + h5py in the env).
Output is uint16 at native spacing; nnssl preprocessing resamples it to 0.44 µm with linear interpolation.

Safety check per volume: on the middle slice, the decoded data `>> 4`, clipped to 255, must equal the stored uint8
`volumes/raw` exactly. This proves the re-decode matches the stored copy. The source files are found through the
zarr attr `source_s3_key` under `--downloads`.

### `b2nd_to_float16.py`: float16 copy of a preprocessed configuration

nnssl stores the z-scored data as float32. After z-scoring, the low mantissa bits are noise that ZSTD cannot
compress, so Dataset603 `median` takes 1.3 TB. float16 keeps a relative precision of 2^-11. On two 603 images the
largest error was 0.062 z (≈ 1.2–1.6 raw 12-bit counts), and only at the brightest voxels (z ≈ 150–210). The error
energy on neurites (z > 3) is 4e-8 of the signal energy, far below what the MAE loss can resolve (mse_fg / zero_fg
≈ 0.8). For any 12-bit image the error is at most 2^-11 × 4095 ≈ 2 raw counts. Training runs under fp16 autocast
anyway, so the first conv already sees fp16 input. A 160³ crop reads faster (11–25 ms vs 16–46 ms). Dataset603
(2026-12-03, job 25553503, 32 CPUs, 89 min): 1569 files, 1299 GB → 570 GB (0.439×; `du` 1.2T → 532G), max |z| 1097,
well below float16's 65504.

The script reads the float32 folder of `--config` (default `median`) and writes `<plans>_<new-config>/` (default
`median_f16`). Each output is the float32 array through the fork's `cast_for_storage`, saved with nnssl's own
`save_case`, with the blosc2 chunks/blocks it picks for a 2-byte dtype. That is exactly what `nnssl_preprocess
-c median_f16` would write. The `.pkl` files are copied unchanged. Every file is written under a `.tmp` name, read back
and compared bit for bit with the cast, then renamed, so a rerun skips finished images. Only when all images converted
does it add the configuration to `nnsslPlans.json` (a copy of `median` with its own `data_identifier` and
`storage_dtype: "float16"`) and write `pretrain_data__median_f16.json`. The float32 folder stays until it is
deleted by hand.

Use the copy by passing the new configuration name: `nnssl_train 603 median_f16 ...` (`SSL_CONFIG=median_f16` in
`sbatch/nnssl/`). The results folder is then `<trainer>__nnsslPlans__median_f16`. For a new dataset, add
`"storage_dtype": "float16"` to the configuration in `nnsslPlans.json` before `nnssl_preprocess` instead of converting
afterwards.

Fork patches behind this (nnssl-novabro, 2026-12-03): `ConfigurationPlan.storage_dtype` (keyword-only, default
`"float32"`, so older plans and checkpoints load unchanged), `cast_for_storage` in `preprocess_and_save` (raises
if |z| > 65504), and `.astype(np.float32)` on the batches of the three `np.stack` loaders in `data_loader_3d.py`
(`nnsslDataLoader3D` already preallocates float32). Tests: `tests/nnssl/test_float16_storage.py`.

Check on Dataset603 (`sbatch/nnssl/nnssl_f16_check_sbatch.sh`, CPU; jobs 25553778 + 25561556, 2026-12-03):
- The Option 1 MAE (trained on float32 `median`) through `mae_recon_check.py` on the same 12 val crops of both
  copies: mse_fg/zero_fg 0.8025 on both; the largest per-crop difference in mse_fg was 0.019 (values 26–281).
- `nnsslDataLoader3D` with the same seeds on both copies, 6 batches: same images and crops, float32 batches, the
  float16 batch equal to the float32 batch rounded to float16 (max error 0.062 z, RMS ≤ 6e-4 z).
- `FISBeMAETrainer` on `median_f16`: augmented batch is torch.float32, train/val step losses finite, and the
  checkpoint's adaptation plan reloads with `storage_dtype: "float16"`. nnU-Net's `like_nnssl` reads that plan by
  key, so the extra key does not change fine-tuning.
- `RECON=0` skips the recon part (13 min). Do not call `on_train_end` with `nnUNet_n_proc_DA=0`: it calls
  `_finish()`, which `SingleThreadedAugmenter` lacks (stock nnssl).

### `mae_recon_check.py`: is the MAE learning anything?

nnssl writes no reconstruction images (`img_log/` stays empty), and its training loss is dominated by dark
background. This script loads a checkpoint into `get_res_enc_l(1, 1)` and reads up to `--max-images` val images from
the preprocessed `.b2nd` files. For each image it takes two crops of the training patch size (`--patch`, default
160³; use 96 192 192 for the native-20x run):
- `bright`: centred on the brightest 32³ block (neurons)
- `center`: the volume centre

It then masks 75 % of 16³ blocks with `BaseMAETrainer.mask_creation` and reconstructs.

| Metric | Meaning |
|---|---|
| `mse_all` / `zero_all` | MSE on all masked voxels vs predicting 0 (= image mean after z-scoring) |
| `mse_fg` / `zero_fg` | same, restricted to masked voxels with z > `--fg-z` (3.0), i.e. neurite signal |

The number to read is the mean of **`mse_fg / zero_fg`** (printed at the end): 1.0 means no better than predicting
0. Our runs reach ≈ 0.81. Outputs: `<out>/recon_metrics.csv` and `<image>_<crop>.png` (Z-MIPs of input / masked
input / reconstruction), by default under `<MAE run dir>/recon_check/`.

### `nnunet_trainers/FISBeFinetuneTrainer.py`: fine-tune trainers

nnU-Net (master) loads these through `nnUNet_extTrainer`. Use them with `nnUNetv2_train_pretrained` on a
`ptPlans_dynamic__<PT_NAME>` plan. The plan is our Dataset501/502 ResEnc-L plan plus the MAE checkpoint path. The
1-channel MAE stem is repeated across the 3 MCFO channels; the decoder and head start random. `--from_scratch`
trains the same class from random init, which is the control arm.

| Class | Recipe | Use |
|---|---|---|
| `FISBeFT` | `DynamicPretrainedTrainer_adam_150ep`: AdamW, lr 1e-4 (MAE) / 3e-4 (scratch), linear warmup → poly, **no** deep supervision, checkpoint every 10 epochs | base of run 1 |
| `FISBeFT_smoke` | 3 epochs, warmup 1 | smoke: weight loading + timing |
| `FISBeFT_100ep` | 100 epochs, warmup 10 (≈ 4.2 h on 1 L40S) | run 1 / run 2 fine-tunes |
| `FISBeFT_sgdds` | `DynamicPretrainedTrainer`: SGD Nesterov 0.99, lr 1e-3 (MAE) / 1e-2 (scratch), 10 % warmup → poly 0.9, **deep supervision on**; meant for 2-GPU DDP (global batch 2) | "Fix A" recipe, base |
| `FISBeFT_sgdds_smoke` | 3 epochs on 2 GPUs | DS + DDP smoke |
| `FISBeFT_sgdds_180ep` | 180 epochs, warmup 18 (≈ 4.2 h on 2 L40S) | Fix A/B phase 1, Option 1 |
| `FISBeFT_sgdds_180ep_rep2`, `_rep3` | identical to `_180ep` | repeat runs: a new class name only gives a separate output folder (nnU-Net is unseeded) |

Two guards are built in:
- **`_guard_weight_loading`**: `nnUNetv2_train_pretrained` turns weight loading off whenever `--c` is passed, even
  on a fresh start. This once trained the "pretrained" arm from random init (job 23982742). `initialize()` now raises
  if the plan names MAE weights, they would not be loaded, and there is no checkpoint to resume from. After a launch,
  check the `.out` for `Pretrained weights loaded into 224 of 224`.
- **`set_deep_supervision_enabled`** is restored to `nnUNetTrainer`'s. `PretrainedTrainer` makes it a no-op, which
  left a single-output decoder facing a deep-supervision loss (smoke 25012689 crashed).

To add a run length, subclass and set only `num_epochs` and `warmup_duration_whole_net` (≈ 10 %). Size it from the
smoke timings so one run fits a single ≤ 5 h job.

## Outputs and naming

| What | Where |
|---|---|
| nnssl raw | `datasets/derived/nnssl_raw/Dataset60{1,2,3}_*/{imagesTr, pretrain_data.json[, selected_20x_volumes.tsv]}` |
| nnssl preprocessed + splits | `datasets/derived/nnssl_preprocessed/Dataset60x_*/` |
| MAE checkpoints, `recon_check/` | `metrics/nnssl/nnssl_results/<ds>/<MAE trainer>__nnsslPlans__<config>/fold_all/` |
| Fine-tune runs | `metrics/nnssl/nnUNet_results/Dataset50x_*/<FT_TR>__ptPlans_dynamic__<PT_NAME>[__from_scratch]__3d_fullres/fold_0/` |
| Decode / scores | `metrics/nnunet/<EXP>/…`, same layout as the baseline |

Dataset ids: 50x = nnU-Net (labelled), 60x = nnssl (unlabelled). Register a new dataset in `datasets/README.md`.
