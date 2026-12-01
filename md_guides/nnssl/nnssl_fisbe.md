# nnssl MAE pre-training → nnU-Net fine-tuning on FISBe

**Goal:** test whether masked-autoencoder (MAE) pre-training with [nnssl](https://github.com/MIC-DKFZ/nnssl)
improves the nnU-Net instance pipeline on FISBe *completely* (see `md_guides/nnunet/nnunet_fisbe.md`).
Everything downstream of the network (region labels, `decode_instances.py`, `score_fisbe.py`, the val grid)
is the nnU-Net baseline's, unchanged. Only the encoder initialisation differs.

**Repo root for all submits:** `/scratch/wmz2007/neuroinfo_fruitfly`. **Every run is one job of at most 5 h**
(user constraint, 2026-11-21). Epoch counts are sized from the smoke test.

---

## Method

1. **Pre-train** (nnssl `BaseMAETrainer`, unchanged except checkpoint frequency): ResEnc-L U-Net, 160³ crops,
   75 % of 16³ blocks zeroed, MSE on the masked voxels, SGD lr 1e-2 + poly, batch 2, 250 iterations/epoch.
   Data = FISBe completely **train + val images only** (18 + 5 volumes; no labels, no test). nnssl is
   single-channel, so each MCFO channel is its own image (69 images). Val loss uses the 5 FISBe val volumes.
2. **Fine-tune** (nnU-Net master `nnUNetv2_train_pretrained`, "Workflow A" = `nnUNetv2_plan_like_dynamic`):
   keeps our Dataset501 `nnUNetResEncUNetLPlans` (patch 128×224×256, batch 2, region labels
   neuron/contact/overlap). nnssl's ResEnc-L is *exactly* that architecture (6 stages, 32–320 features,
   blocks 1,3,4,6,6,6, 3³ kernels), so every encoder weight transfers; the 1-channel stem is repeated to the
   3 channels, the decoder and head start random.
   Trainer `FISBeFT` = `DynamicPretrainedTrainer_adam_150ep` (AdamW, linear warmup → poly, no deep supervision)
   with a smaller epoch count.
3. **Control:** the same trainer and plan with `--from_scratch` (random init, lr 3e-4 vs 1e-4). The
   1000-epoch nnU-Net baseline is not a clean control (deep supervision on, SGD, 40 h).
4. **Score:** val decode grid (`final` rows) → frozen setting on test, exactly as the baseline.

## Artifact map

| What | Path |
|---|---|
| nnssl (editable, submodule) | `nnssl-novabro/`: fork `NovaBro/nnssl-novabro`, branch `fisbe-mae` = MIC-DKFZ 3d774e94 + our trainer |
| nnU-Net master clone (editable, gitignored) | `nnUNet_ssl/` @ ced6fd7 (2.9.0 dev; `nnUNet/` v2.8.1 stays for the baseline) |
| Overlay / conda env | `env/nnssl.ext3` → `/ext3/miniforge3/envs/nnssl` (py 3.12, torch 2.8.0+cu128, torchvision 0.23.0, timm ≤ 1.0.16) |
| Converter (tif → nii.gz + pretrain json + split) | `nnssl_work_folder/fisbe_to_nnssl.py` |
| MAE trainers (committed in the nnssl fork) | `nnssl-novabro/src/nnssl/training/nnsslTrainer/masked_image_modeling/FISBeMAETrainer.py` |
| Fine-tune trainers (`nnUNet_extTrainer`) | `nnssl_work_folder/nnunet_trainers/FISBeFinetuneTrainer.py` |
| MAE reconstruction check | `nnssl_work_folder/mae_recon_check.py` |
| Jobs | `sbatch/nnssl/nnssl_{env_install,prep,smoke,pretrain,finetune,predict}_sbatch.sh`, shared `nnssl_common.sh` |
| Logs / GPU util | `sbatch/nnssl/logs/`, `gpu_log/nnssl/` |
| nnssl raw | `datasets/derived/nnssl_raw/Dataset601_FISBeCompletelyMAE/{imagesTr/<case>_c<k>.nii.gz, pretrain_data.json}` |
| nnssl preprocessed | `datasets/derived/nnssl_preprocessed/Dataset601_FISBeCompletelyMAE/` (`nnsslPlans_noresample/`, `splits_final.json`) |
| nnssl results (MAE checkpoints, `recon_check/`) | `metrics/nnssl/nnssl_results/Dataset601_FISBeCompletelyMAE/<trainer>__nnsslPlans__noresample/fold_all/` |
| nnU-Net preprocessed (private copy of Dataset501 + `ptPlans_dynamic__FISBeMAE.json`) | `datasets/derived/nnUNet_preprocessed_ssl/Dataset501_FISBeCompletely/` |
| Fine-tune results | `metrics/nnssl/nnUNet_results/Dataset501_FISBeCompletely/<FT_TR>__ptPlans_dynamic__FISBeMAE[__from_scratch]__3d_fullres/fold_0/` |
| Val tuning / test outputs | `metrics/nnunet/{fisbe501_mae_ft,fisbe501_scratch_lr1e-4,fisbe501_scratch_lr3e-4}/` |
| Web viewer | "nnU-Net" group in the Predictions dropdown (`web/server/services/nnunet_loader.py`, set id `nnunet:<exp>/<setting>`, scores at rm1500; env vars in `web/README.md`) |

## Stages and commands

```text
S1 env install            sbatch sbatch/nnssl/nnssl_env_install_sbatch.sh                       (CPU)
S2 data                   sbatch sbatch/nnssl/nnssl_prep_sbatch.sh                              (CPU, partition cs)
S3 smoke + timing         sbatch sbatch/nnssl/nnssl_smoke_sbatch.sh                             (L40S, ~1 h)
S4 MAE pre-train          MAE_TR=FISBeMAETrainer_<N>ep sbatch --export=ALL sbatch/nnssl/nnssl_pretrain_sbatch.sh
S5a scratch control       ARM=scratch FT_TR=FISBeFT_<M>ep sbatch --export=ALL sbatch/nnssl/nnssl_finetune_sbatch.sh
                          (can run in parallel with S4)
S5b pretrained finetune   ARM=pretrained FT_TR=FISBeFT_<M>ep MAE_CKPT=<S4 checkpoint_final.pth> \
                            sbatch --export=ALL sbatch/nnssl/nnssl_finetune_sbatch.sh
S6 val decode tuning      per arm (lines 1-10 of the grid are the `final` rows):
                          EXP=fisbe501_mae_ft NPZ_DIR=<run dir>/validation_final \
                            GRID=nnunet_work_folder/val_tune_grid.txt sbatch --export=ALL --array=1-10 \
                            sbatch/nnunet/nnunet_decode_eval_sbatch.sh
                          python3 nnunet_work_folder/collect_scores.py metrics/nnunet/fisbe501_mae_ft/val_tune
S7 test                   ARM=.. FT_TR=.. EXP=.. sbatch --export=ALL sbatch/nnssl/nnssl_predict_sbatch.sh
                          SPLIT=test EXP=.. NAME=<best> CKPT=final MODE=.. T_FG=.. T_C=.. MIN_CORE=.. \
                            RM_LIST="1500 500 800" sbatch --export=ALL sbatch/nnunet/nnunet_decode_eval_sbatch.sh
```

## Gotchas

- nnssl needs **Python ≥ 3.12**; the baseline env is 3.11. nnssl + nnU-Net master share one env (compatible pins:
  dynamic-network-architectures < 0.5; timm ≥ 1.0 and ≤ 1.0.16).
- nnssl's default preprocessing config is **`onemmiso`** (spacing 1): with our 0.44 µm spacing it would shrink
  each axis 2.27×. Always `-c noresample`.
- nnssl only reads `.nii/.nii.gz/.nrrd` (its path rewrite raises on `.tif`), hence the nii.gz copy of the images.
- nnssl's default split puts `int(n_subjects / 100)` = 0 subjects in val for 23 subjects; the converter writes
  `splits_final.json` itself (subject id = `Dataset601_FISBeCompletelyMAE__fisbe_completely__<case>`).
- nnssl finds trainers only inside its package → our trainer is committed in the fork (submodule `nnssl-novabro/`, branch `fisbe-mae`).
- Fine-tune trainers live in `nnssl_work_folder/nnunet_trainers/`, **not** `nnunet_work_folder/trainers/`: the 2.8.1
  baseline imports every module in its ext folder and would crash on 2.9-only imports.
- nnU-Net 2.9 adds a sampling-location store to the preprocessed folder; that is why the fine-tune uses the
  private copy `datasets/derived/nnUNet_preprocessed_ssl/` (the original is re-staged by the baseline chain).
- **Never start `nnUNetv2_train_pretrained` with `--c` when there is nothing to resume**: the launcher sets
  `use_pretrained_weights = not (--c or --from_scratch)`, so the MAE weights are silently skipped. The job passes `--c`
  only if `checkpoint_latest` exists, and `FISBeFT.initialize` raises if the plan names weights that will not load.
  Check for `[Dynamic Adaptation] Pretrained weights loaded into 224 of 224` in the job's .out.
- `--from_scratch` changes the plan name to `ptPlans_dynamic__FISBeMAE__from_scratch` (separate result folder) and
  ignores the checkpoint path in the plan.
- nnssl writes no reconstruction images by default (`img_log/` stays empty); use `mae_recon_check.py`.
  Its `mse_fg / zero_fg` ratio (masked neurite voxels vs predicting 0) is the useful number: the training loss
  is dominated by dark background.

## Status

| Stage | Status |
|---|---|
| S1 env install | DONE 23977075 (38 min): torch 2.8.0+cu128, nnunetv2 2.9.0, timm 1.0.16, pip check clean |
| S2 data | DONE 23977243 (21 min): 69 images, nnssl preprocessed 18 GB (spacing 0.44 kept, shapes unchanged); private nnU-Net copy 11 GB |
| S3 smoke | DONE 23977245 (37 min, L40S gl058): MAE 75.7 s/epoch (epoch 1 228 s compile), GPU 94 %, 15 GB; recon after 3 epochs mse_fg/zero_fg 0.863. Finetune: 224/224 encoder tensors (90.3M params) loaded, 138.5 s/epoch (epoch 1 269 s), GPU 98 %, 26 GB; final --npz val of 5 volumes 12.7 min |
| Sizing | `FISBeMAETrainer_180ep` (~3.9 h), `FISBeFT_100ep` (warmup 10, ~4.2 h) |
| S4 MAE | DONE 23982740 (3 h 55 m, 74.6 s/epoch): train loss 1.17 → 0.83, val 0.92 → 0.83 (5-epoch means); recon_check (12 val crops) mse_fg/zero_fg **0.814** (0.863 after 3 epochs) |
| S5a scratch (lr 3e-4) | DONE 23982741 (4 h 13 m): validation_final Dice neuron 0.720 / contact 0.011 / overlap 0.009 |
| S5b pretrained, 1st try | **INVALID** 23982742: MAE weights never loaded (fresh start with `--c` → `use_pretrained_weights=False`). Kept as a 2nd scratch control at lr 1e-4: folder `..._3d_fullres_noMAE_lr1e-4`, Dice neuron 0.728 / contact 0.002 / overlap 0.000 |
| S5b pretrained, rerun | DONE 24087995 (4 h 13 m; MAE weights loaded 224/224): validation_final Dice neuron **0.737** / contact 0.020 / overlap 0.013; val loss ep100 −0.246 (scratch −0.222 / −0.229) |
| Baseline (nnU-Net, 1000 ep, DS) | DONE 23876718: validation_final Dice 0.760 / 0.002 / 0.000; validation_best 0.678 / 0.037 / 0.012 |
| S6 val decode grid | DONE 2026-11-22 (96/96 tasks; rm1500, 5 val volumes / 21 neurons, best setting per run = max mean S): baseline 1000 ep **0.4405** (final_cc_t03; best-ckpt rows ≤ 0.271) · scratch lr3e-4 **0.4129** (final_ct_f04_c03_m20; cc 0.349) · scratch lr1e-4 **0.4011** (final_ct_f04_c03_m20; cc 0.337) · MAE lr1e-4 **0.3690** (final_cc_t03; contact 0.367). MAE init: best voxel Dice but lowest instance S. Rankings: `metrics/nnunet/<exp>/val_tune/ranking_rm1500.csv` |
| S7 test | DONE 2026-11-22 (predict 24122722/3/4, decode 24122725/6/7; completely test 7 volumes / 34 neurons, frozen val settings). S mean / pooled at rm1500: baseline **0.592 / 0.502** · MAE **0.557 / 0.461** · scratch lr3e-4 **0.499 / 0.424** (rm800: 0.579 / 0.521 / 0.428; rm500: 0.549 / 0.498 / 0.432). PPP opexp5-e1.3 rm1500: 0.3046 / 0.3028. With each run's own best val decode, MAE vs scratch flips (val scratch +0.044, test MAE +0.058). **Same decode for all (cc t0.3, job 24167171, 2026-11-23):** test S mean/pooled rm1500 scratch lr3e-4 0.505 / 0.452 (rm800 0.464, rm500 0.457) → MAE ahead on test (+0.052 mean) AND val (0.369 vs 0.347 / 0.336) at every rm; one seed per run, so modest evidence |

Note: nnU-Net 2.9 writes `checkpoint_*.safetensors` (not `.pth`); the job scripts accept either. nnssl still writes `.pth`.

## Run 2: MAE on FISBe + 500 himanshu_20x_2k volumes (Dataset602)

User decisions 2026-11-23: native 20x grid (no resampling), 500 of 2000 himanshu_20x_2k volumes (stratified
brain/VNC, seed 0 → 317 / 183), keep the 69 FISBe completely train+val images, 4-GPU DDP with total batch 8.
Patch (Z, Y, X) = (96, 192, 192) because 20x stacks are only 93–177 slices (160³ would be mostly padding).

| Step | Job / status |
|---|---|
| Option 1: scratch lr3e-4 re-decoded with cc t0.3 on test | DONE 24167171 (see S7 row) |
| Option 2: web viewer restart | DONE 24168557 (cs629) |
| Prep (`nnssl_prep20x_sbatch.sh`: converter `mcfo20x_to_nnssl.py` + nnssl preprocess noresample) | 24191911 FAILED: 1 near-blank VNC volume (SS65692, u8 max 2–10) broke blosc2 → excluded + replaced (seed+1); rerun 24213268 → DONE 24213268 (1 h 47 m): 1569 images (SS65692 → SS26967-20170210_25_A1 VNC), 84 GB, native grids (median 1.0 × 0.52 × 0.52 µm) |
| DDP smoke | skipped (2026-11-24): 24228466 waited 22 h for a whole node (Priority) → cancelled; folded into the MAE job |
| MAE pretrain | DONE 24397092 (2026-11-24, 4 h 01 m, tandon_priority): `FISBeMAE20xTrainer_160ep`, 4 L40S DDP, 48 CPUs, 240 GB, no staging. 160 epochs, 71 s/epoch median (epoch 0 1465 s = 4-rank compile + warm-up), GPU 86 %. Train 1.01 → 0.70, val 1.01 → 0.85; recon mse_fg/zero_fg 0.813 (96×192×192 crops; run 1 0.814 at 160³) |
| Finetune `PT_NAME=FISBeMAE20x ARM=pretrained FT_TR=FISBeFT_100ep` | DONE 24930839 (4 h 18 m; 224/224 tensors loaded): validation_final Dice neuron 0.734 / contact 0.019 / overlap 0.015 (run 1 MAE 0.737 / 0.020 / 0.013) |
| Val grid rows 1–10 | DONE 24957084: best final_cc_t03 S mean / pooled 0.364 / 0.360 (MAE run 1 0.369 / 0.343, scratch lr3e-4 cc 0.347 / 0.333) |
| Test predict + cc t0.3 decode | DONE predict 24957688 (22 m) → decode 24957689 (21 m). Test S mean / pooled rm1500: **0.559 / 0.475** (avF1 0.575, C 0.544, FS 2, FM 7, 29 pred / 34 GT); rm800 0.537 / 0.447; rm500 0.491 / 0.419. vs MAE run 1 0.557 / 0.461, scratch 0.505 / 0.452, baseline 0.592 / 0.502 → adding 500 20x volumes ≈ no change over FISBe-only MAE |

## Fix A + Fix B (approved 2026-11-28, defaults)

**A (stronger finetune within 5 h):** recipe `FISBeFT_sgdds` = nnU-Net 2.9 `DynamicPretrainedTrainer` (SGD Nesterov
0.99; lr 1e-3 MAE / 1e-2 scratch; 10 % linear warmup → poly 0.9) **with deep supervision** (flag set in `__init__`;
on_train_start applies it), 2-GPU DDP with the plan's global batch 2 (1 per GPU). Compile: 8 inductor threads and a
persistent cache under `/scratch/wmz2007/.cache/{torchinductor,triton}_{nnssl,nnunet}` (both `*_common.sh`).
Finetune job: `NUM_GPUS`; a non-zero exit of the training process is tolerated when checkpoint_final exists (nnU-Net's
DDP + batch 1 + DS + compile validation crash → the job's `--val` step redoes it).
**B (learnable contact):** labels with contact radius r (`fisbe_to_nnunet.py --contact-radius r --link-images-from
Dataset501`), r = 2 → Dataset502_FISBeContactR2, r = 3 → Dataset503_FISBeContactR3; r picked by the oracle decode
ceiling (r = 1 oracle: contact S 0.865 vs cc 0.689), then `nnssl_preprocess_contact_sbatch.sh R=<r>` (plans moved
from 501, fingerprint/splits copied). Val grid for contact runs: `nnunet_work_folder/val_tune_grid_contact.txt`.

| Step | Job / status |
|---|---|
| A-ctrl: stock `nnUNetTrainer_100epochs`, scratch, 2.8.1 env, 1 GPU | submitted 25012688 (tandon_priority, 5 h) |
| A-smoke: `FISBeFT_sgdds_smoke`, MAE run 1 init, 2 GPUs | 25012689 FAILED: PretrainedTrainer.set_deep_supervision_enabled is a no-op → decoder single-output vs DS loss; restored nnUNetTrainer's in FISBeFT_sgdds → rerun 25020314 → **DONE**: DDP + DS OK, 224/224 tensors, 72.4 s/epoch (1.9× vs 1 GPU), in-process val OK (11.7 min), 13 min DDP startup gap before epoch 0 |
| B-prep: labels r = 2, 3 + oracle npz (CPU) | DONE 25012690 (7 min): r=1 regression exact; contact+overlap share of fg r1 0.99 % / r2 1.76 % / r3 2.57 % |
| Oracle decode r = 2 / r = 3 (contact f0.5 c0.5 m20) | DONE: val S mean r1 0.865 / **r2 0.860** / r3 0.826 (cc 0.689) → **r = 2 chosen**; preprocess Dataset502: 25016112 FAILED (target dir missing → mkdir added), rerun 25016217 |
| Phase 1 (`FISBeFT_sgdds_180ep`, 2 GPUs each, ≤ 5 h, tandon_priority) | submitted 2026-11-28: A1 MAE/501 25026391, A2 scratch/501 25026392, B1 scratch/502 25026400, B2 MAE/502 25026402 (B afterok plan-502 job 25026381) |
| Phase 1 results (val Dice n/c/o) | A-ctrl stock 100 ep 0.701/0.008/0.000 (25012688, 4 h 33 m) · **A1** MAE 0.755/0.025/0.007 · A2 scratch 0.736/0.013/0.003 · B1 scratch r2 0.723/0.021/0.000 · B2 MAE r2 0.744/0.022/0.000 (all 180 ep × ~74 s, 4 h 16–27 m, no val crash). Wide contact still ~unlearned |
| Phase 2 (2026-11-28 19:05) | val grids (contact grid, 12 rows): stock100 25043881, A1 25043882, A2 25043880, B1 25043879, B2 25043883 · test predict: stock100 25043884, A1 25043885, A2 25043886, B1 25043887, B2 25043888 · test cc t0.3: 25043889–93 · EXP: fisbe501_stock100 / fisbe501_sgdds_mae / fisbe501_sgdds_scratch / fisbe502_sgdds_scratch / fisbe502_sgdds_mae |

### Fix A + B results (2026-11-28; val = 5 volumes / 21 neurons, test = 7 / 34; rm1500 S mean / pooled)

| Run | Val best setting (S) | Val cc t0.3 | **Test cc t0.3** | Test rm800 / rm500 (cc) |
|---|---|---|---|---|
| Baseline nnU-Net 1000 ep (reference) | cc t0.3 0.441 | 0.441 | **0.592 / 0.502** | 0.579 / 0.549 |
| A-ctrl stock `nnUNetTrainer_100epochs` | cc t0.3 0.346 | 0.346 | 0.522 / 0.452 | 0.463 / 0.454 |
| A2 scratch, SGD+DS 180 ep, 501 | cc t0.3 0.354 | 0.354 | 0.567 / 0.469 | 0.527 / 0.518 |
| A1 MAE run 1, SGD+DS 180 ep, 501 | ct f0.5 c0.3 m20 0.420 | 0.417 | 0.557 / 0.478 | 0.541 / 0.523 |
| **B1 scratch, SGD+DS 180 ep, 502 (r = 2)** | ct f0.4 c0.5 m100 0.415 | 0.346 | **0.583 / 0.497** | 0.559 / 0.534 |
| B2 MAE run 1, SGD+DS 180 ep, 502 | cc t0.3 0.414 | 0.414 | 0.552 / 0.472 | 0.533 / 0.496 |
| (earlier) MAE run 1, AdamW 100 ep | cc t0.3 0.369 | 0.369 | 0.557 / 0.461 | 0.521 / 0.498 |
| (earlier) scratch lr3e-4, AdamW 100 ep | ct 0.413 | 0.347 | 0.505 / 0.452 | 0.464 / 0.457 |

Best-val (frozen) contact settings on test (decodes 25048196 / 25048197):
- **B1 `final_ct_f04_c05_m100`: test S 0.605 / 0.543 (rm1500), 0.581 (rm800), 0.563 (rm500); avF1 0.630, C 0.581, FS 5, FM 3** → above the 1000-epoch baseline (0.592 / 0.502; FM 7) in one 4.3 h 2-GPU job. First model where the contact decode helps on test.
- A1 `final_ct_f05_c03_m20`: 0.566 / 0.495 (rm1500), 0.551 (rm800), 0.527 (rm500).
Conclusions: training recipe/length dominates; wide-contact labels (r = 2) + contact decode give the best instance result even though voxel contact Dice stays ~0.02; MAE init gives no reliable gain under the SGD+DS recipe (val up, test flat). One seed per arm.

### B1 confirmation (2026-11-28, then Option 1 = curated 20x MAE)

User: confirm B1 first, then "option 1" (12-bit re-decode of the 20x h5j → 0.44 µm isotropic → 50/50 with FISBe → MAE →
finetune with the B1 recipe), strictly in that order.

| Step | Job / status |
|---|---|
| B1 repeat: identical config, trainer alias `FISBeFT_sgdds_180ep_rep2` (separate folder; nnU-Net is unseeded) | finetune 25059167 → val grid 25059168, test predict 25059169 → test cc t0.3 25059170, test ct f0.4 c0.5 m100 25059172 (EXP `fisbe502_sgdds_scratch_rep2`) |
| Baseline with B1's frozen decode `ct f0.4 c0.5 m100` (like-for-like) | test 25059174, val 25059175 (EXP `fisbe501_resencL_f0`) |
| **B1 repeat RESULT** (2026-11-29) | finetune 4 h 17 m; val Dice 0.728/0.005/0.000; val best cc t0.4 0.407 (ct f0.4 c0.5 m100 0.403; B1 0.415). **Test with B1's frozen decode: 0.523 / 0.470 vs B1 0.605 / 0.543** (cc t0.3 0.514 vs 0.583) → **not confirmed**; identical runs differ by ~0.08 S on test |
| Baseline with `ct f0.4 c0.5 m100` | val 0.439 (cc 0.441); test 0.567 / 0.454 (cc 0.592 / 0.502) → contact split hurts the baseline (its contact head is unlearned) |
| Option 1 | waiting for user decision after the B1 report (evaluation noise) |

## File-quota compaction + Option 1 (curated 20x MAE), started 2026-11-29

User decisions: B1 not confirmed → Option 1 **with repeats** (1 curated MAE → 3 finetunes + 1 more scratch = 3 vs 3,
B1 recipe on Dataset502), **same 500 volumes** as run 2; compaction: decode outputs + re-chunk himanshu_20x_2k + archive old 63x.

| Item | Job / status |
|---|---|
| Decode outputs: `decode_instances.py` now writes (128, 512, 512) chunks; existing `metrics/nnunet/*/*/*/pred/*.zarr` re-chunked by `data_download_methods/rechunk_zarr.py` (lossless, verified, resumable) | 25099767 |
| `datasets/flylight/himanshu_20x_2k` raw + raw_normalized → (1, 128, 512, 512) chunks (same tool) | 25099768 |
| Archive old 63x `datasets/flylight/himanshu` → `/archive/wmz2007/misc/fisbe_himanshu_63x_oldlist_2026-11.tar` (dtn011, tar --compare + sha256; **no delete until the user approves the manifest**) | log `/scratch/wmz2007/archive_staging/archive_himanshu63x.log` |
| nnssl env: + PyAV 19.0.2, h5py 3.16 (`nnssl_env_install_sbatch.sh` step 4) | 25099769 DONE |
| Option 1 data: Dataset603_FISBeMAE20x12b (`mcfo20x_12bit_to_nnssl.py`: h5j → uint16 nii.gz native; plan `median` spacing 0.44, order 1; same subjects/split as 602) | `nnssl_prep20x12b_sbatch.sh` 25099883 |
| Option 1 MAE: `FISBeMAE20xCurTrainer_160ep` (160³, batch 8 on 4 GPUs, **50/50 FISBe/20x crop sampling**), SSL_CONFIG=median | pending |
| Option 1 finetunes (Dataset502, `FISBeFT_sgdds_180ep` + `_rep2` + `_rep3`, PT_NAME=FISBeMAE20xCur) + scratch `_rep3` | pending |

