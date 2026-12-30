# nnU-Net v2 on FISBe — instance segmentation via region labels

**Goal:** run [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) on FISBe *completely* and get
**instance** segmentations scored with the same FISBe metrics as PatchPerPix (PPP) and BiaPy.

> **Since 2026-12-02 there is one nnU-Net: master (`nnUNet_ssl/` @ ced6fd7, `env/nnssl.ext3`)**, the same install the
> nnssl fine-tuning uses. The first baseline ran on v2.8.1 (`nnUNet/`, `env/nnunet.ext3`,
> `datasets/derived/nnUNet_preprocessed`); a master retrain matched it on test (section "Baseline on nnU-Net master"),
> so those three were deleted. The 2.8.1 run itself stays in `metrics/nnunet/nnUNet_results` (`.pth`; master can
> predict with it: `nnUNet_results=$PWD/metrics/nnunet/nnUNet_results`). Sections below that mention 2.8.1 are history.

**Repo root for all submits:** `/scratch/wmz2007/neuroinfo_fruitfly` (scripts use `SLURM_SUBMIT_DIR`).

**Which `metrics/nnunet/` folder is which experiment, and why it was run:**
[`../experiments/nnunet_experiments.md`](../experiments/nnunet_experiments.md).

---

## Method in one paragraph

nnU-Net is semantic-only. Its usual instance recipe (border–core, `acvl_utils`) fails on 1–3-voxel
neurites: even a perfect prediction scores S ≈ 0.47 on easy test volumes, because it splits each neuron
into many pieces. BiaPy's distance+watershed failed here for the same reason. So we train
**stock nnU-Net on nested region labels** built from `volumes/gt_instances`:

| label | meaning | region |
|---|---|---|
| 0 | background | — |
| 1 | neuron (in ≥ 1 GT instance) | neuron = {1,2,3} |
| 2 | contact (neuron voxel whose 26-neighbourhood touches a *different* instance) | contact = {2,3} |
| 3 | overlap (in ≥ 2 GT instances) | overlap = {3} |

nnU-Net trains three sigmoid heads (`regions_class_order [1,2,3]`). `decode_instances.py` turns the
probabilities into instances in two ways:
- **`cc`** — 26-connected components of `p_neuron > t_fg` (plain baseline).
- **`contact`** — remove `p_contact > t_c` from the foreground, take 26-connected cores, drop cores under
  `min_core` voxels, then flood each multi-core foreground component from its cores (geodesic nearest core).

Thresholds are tuned on the 5 val volumes (rm1500, MEAN S), then frozen and applied once to test.

---

## Artifact map

| What | Path |
|---|---|
| nnU-Net clone (master @ ced6fd7, 2.9 dev, editable install, gitignored) | `nnUNet_ssl/` (v2.8.1 `nnUNet/` deleted 2026-12-02) |
| Overlay / conda env | `env/nnssl.ext3` → `/ext3/miniforge3/envs/nnssl` (py 3.12, torch 2.8.0, nnunetv2 master + nnssl; built by `sbatch/nnssl/nnssl_env_install_sbatch.sh`) |
| Converter (zarr → nnU-Net raw) | `nnunet_work_folder/fisbe_to_nnunet.py` |
| Custom trainer (`nnUNet_extTrainer`) | `nnunet_work_folder/trainers/nnUNetTrainer_ckpt10.py` (stock + checkpoint every 10 epochs) |
| Instance decoder | `nnunet_work_folder/decode_instances.py` |
| FISBe scorer (PPP-identical evalinstseg call) | `nnunet_work_folder/score_fisbe.py` |
| Val tuning grid / ranking | `nnunet_work_folder/val_tune_grid.txt`, `nnunet_work_folder/collect_scores.py` |
| Shared job settings | `sbatch/nnunet/nnunet_common.sh` |
| Jobs | `sbatch/nnunet/nnunet_{gpu_check,prep,benchmark,train,predict,decode_eval,convert_infer}_sbatch.sh`, `nnunet_submit_train.sh` |
| Logs | `sbatch/nnunet/logs/`, GPU util `gpu_log/nnunet/` |
| nnU-Net raw | `datasets/derived/nnUNet_raw/Dataset501_FISBeCompletely/` (imagesTr 23, labelsTr 23, imagesTs 7, `splits_final.json`) |
| nnU-Net preprocessed | `datasets/derived/nnUNet_preprocessed_ssl/Dataset501_FISBeCompletely/` (+ master `fg_sampling/` store) |
| nnU-Net results | `metrics/nnunet/nnUNet_results_master/Dataset501_FISBeCompletely/nnUNetTrainer_ckpt10__nnUNetResEncUNetLPlans__3d_fullres/fold_0/` (2.8.1 run: `metrics/nnunet/nnUNet_results/...`) |
| Val tuning / test outputs | `metrics/nnunet/fisbe501_resencL_f0_master/{val_tune,test}/` (2.8.1 run: `fisbe501_resencL_f0`) |

## Data facts used

- FISBe spacing is **0.44 µm isotropic** (FISBe paper §2.1); the zarrs carry no spacing. Every image
  folder gets `<case>.json` = `{"spacing":[0.44,0.44,0.44]}`. Without it Tiff3DIO assumes (1,1,1) and
  nnU-Net would resample 2.27× per axis.
- All 3 MCFO channels kept (`_0000/_0001/_0002`, uint16), per-image z-score normalization.
- Fold 0 = FISBe split: 18 train / 5 val (`splits_final.json`, copied to preprocessed by the planner).
  7 test volumes are in `imagesTs/` and only used for prediction.
- `partly` (71 samples) is **not** used yet: zero there means "background or unlabelled neuron".
- Overlap voxels exist in 12 / 30 completely samples (≤ 1.7 % of foreground).

---

## Stages and commands

```text
S1 env install + GPU check   sbatch sbatch/nnssl/nnssl_env_install_sbatch.sh       (env/nnssl.ext3, nnU-Net master)
                             sbatch --dependency=afterok:<id> sbatch/nnunet/nnunet_gpu_check_sbatch.sh
S2+S3 convert + plan/prep    sbatch sbatch/nnunet/nnunet_prep_sbatch.sh            (CPU, partition cs)
S4 benchmark (5 epochs)      sbatch sbatch/nnunet/nnunet_benchmark_sbatch.sh       (L40S, 32 CPUs)
S5 train fold 0, 1000 ep     bash sbatch/nnunet/nnunet_submit_train.sh 5            (chained 12 h jobs, --c)
                             -> also exports validation_final/ and validation_best/ probabilities
S6 val decode tuning         GRID=nnunet_work_folder/val_tune_grid.txt sbatch --export=ALL --array=1-14 \
                               sbatch/nnunet/nnunet_decode_eval_sbatch.sh
                             python3 nnunet_work_folder/collect_scores.py metrics/nnunet/fisbe501_resencL_f0_master/val_tune
S7 test                      CKPT=<final|best> sbatch --export=ALL sbatch/nnunet/nnunet_predict_sbatch.sh
                             SPLIT=test NAME=<best val setting> CKPT=.. MODE=.. T_FG=.. T_C=.. MIN_CORE=.. \
                               RM_LIST="1500 500 800" sbatch --export=ALL sbatch/nnunet/nnunet_decode_eval_sbatch.sh
```

Runtime activation (any job):

```bash
singularity exec --nv --overlay env/nnssl.ext3:ro \
  /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh; conda activate /ext3/miniforge3/envs/nnssl; nnUNetv2_train ...'
```

Set `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` and `nnUNet_extTrainer` as in
`sbatch/nnunet/nnunet_common.sh`. Host environment variables pass into the container.

## Numbers to beat (completely test, 7 volumes, 34 neurons)

| Baseline | rm | S mean / pooled | avF1 mean | C mean |
|---|---|---|---|---|
| PPP `opexp5-e1.3-rm1500` @ 23000 | 1500 | **0.3046 / 0.3028** | 0.1913 | 0.4180 |
| PPP same run | 500 | 0.2848 / 0.2691 | | |
| BiaPy v2 (approximate; outputs deleted) | 500 | 0.3193 / 0.2471 | 0.0641 | |
| FISBe leaderboard PPP | — | 0.34 | 0.29 | 0.40 |

## Gotchas

- nnU-Net ≥ 2.6 needs Python ≥ 3.10, so it cannot use the py3.9 `ppp` overlay.
- Pin torch **and** torchvision together. timm (pulled in via dynamic-network-architectures) otherwise
  upgrades torch, and resolving any `-tr` variant then crashes on `torchvision::nms`.
  torch 2.9.* is excluded by nnU-Net (3D-conv AMP regression).
- `nnUNetv2_predict` without `-f` tries folds 0–4 and fails: always pass `-f 0`.
- `nnUNetv2_train --val --val_best` overwrites `validation/`. The train job copies the folders out to
  `validation_final/` and `validation_best/`.
- The CLI does not set OMP/MKL threads; `nnunet_common.sh` exports them, and `nnUNet_n_proc_DA` explicitly.
  The default is capped by the node's 128 cores, not the SLURM allocation.
- `nnUNetTrainerBenchmark_5epochs_noDataLoading` does not support region labels (1-channel dummy target).
- evalinstseg silently centre-crops a prediction whose ZYX all differ from GT. The decoder and scorer
  assert exact shapes.
- Use 26-connectivity everywhere. The acvl helpers' 6-connectivity shatters thin neurites.
- cpu_short QOS caps a user at 120 GB in total; CPU jobs here use partition `cs` (QOS cpu48).

## Status

| Stage | Status |
|---|---|
| S1 env install + GPU check | DONE 2026-11-20 (23853809, 23853810): torch 2.8.0+cu128 on L40S; ResEnc-L-like 128³ bs2 step 0.14 s compiled, 6 GB |
| S2–S3 convert + plan/prep | DONE (23854296, 10 min): 23 train+val, 7 test; plan patch 128×224×256, bs 2, 0.44 iso, z-score ×3; preprocessed 11 GB; overlap counts match GT scan |
| Oracle decode check (val, GT-derived probs, rm1500) | DONE: cc S 0.689 mean / 0.671 pooled; contact S 0.865 / 0.812 (decode ceilings) → `metrics/nnunet/oracle/val_tune/` |
| GT ceilings, val + test (`nnunet_gt_oracle_sbatch.sh`, job 25558461, rm1500, S mean / pooled) | DONE 2026-12-03: GT itself 1.000; flat single-label GT val 0.998 / 0.997, test 1.000 / 1.000; r1 cc val 0.689 / 0.671, test 0.835 / 0.771; r1 contact val 0.865 / 0.812, test 0.958 / 0.950; r2 contact val 0.860 / 0.806, test 0.943 / 0.922 → `metrics/oracle/<split>/` (`ranking_rm1500.csv`); report `md_guides/experiments/fisbe_gt_ceilings.md` |
| S4 benchmark | DONE 23869024: fastest epoch 142.6 s on L40S (1000 ep ≈ 40 h) |
| S5 train fold 0 | 23869025 cancelled at epoch 39 (resumes from epoch-29 checkpoint) → 12 h chain 23876715 → 16 → 17 → 18 (afterany, --c) |
| S6–S7 | DONE 2026-11-22: val best `final_cc_t03` S 0.4405; test rm1500 S 0.592 mean / 0.502 pooled |
| S8 Himanshu inference (no GT) | submitted 2026-11-24, see below |

## Himanshu inference (no GT, baseline `checkpoint_final`)

Decode = frozen val setting `final_cc_t03` (cc, t_fg 0.3), no size filter, no scoring. nnU-Net reads each
volume's spacing sidecar, predicts on its 0.44 µm grid and writes probabilities back on the input grid,
so the 20x and 63x sets are fed at their native grids.

| Set | Input grid | Convert | Predict | Decode |
|---|---|---|---|---|
| `himanshu_r044` | 0.44 iso (`SPACING="0.44 0.44 0.44"`) | 24405203 | 24405204 (6 h) | 24405205 |
| `himanshu_20x` | native 0.52×0.52×1.0 (`SPACING_ATTR=voxel_size_um`) | 24405206 | 24405207 (10 h) | 24405208 |
| `himanshu` (63x) | native 0.19×0.19×0.38, up to 1.84 Gvox/vol | 24405209 | 24405262 (12 h, NPP=1 NPS=2) | 24405263 (WORKERS=2) |

Outputs: input tifs `datasets/derived/nnUNet_raw/infer_<DS>/imagesTs`; probabilities
`metrics/nnunet/fisbe501_resencL_f0/<DS>/nnunet_out_final`; instances `.../<DS>/final_cc_t03/pred/<case>.zarr`
(`volumes/pred_instance`). The 63x probabilities are large (~85 GB est.).

```bash
DS=himanshu_20x SPACING_ATTR=voxel_size_um sbatch --export=ALL sbatch/nnunet/nnunet_convert_infer_sbatch.sh
CKPT=final CONTINUE=1 INPUT_DIR=$PWD/datasets/derived/nnUNet_raw/infer_$DS/imagesTs \
  OUT_DIR=$PWD/metrics/nnunet/fisbe501_resencL_f0/$DS/nnunet_out_final \
  sbatch --export=ALL --time=10:00:00 sbatch/nnunet/nnunet_predict_sbatch.sh
SPLIT=$DS GT_DIR=none NAME=final_cc_t03 CKPT=final MODE=cc T_FG=0.3 \
  sbatch --export=ALL sbatch/nnunet/nnunet_decode_eval_sbatch.sh
```

- Web viewer: `web-viewer/server/services/nnunet_loader.py` merges `<exp>/<dataset>/<setting>` leaves into the
  `nnunet:<exp>/<setting>` set (stems `<dataset>/<case>`, so `himanshu` never matches `himanshu_r044`).
  The server has no `--reload`, so loader changes need a web job restart.
- `l40s_public` rejects a 1-GPU job with `--mem=300g` ("GPU job setup is not valid"); 250g works.
  For 63x keep NPP=1 NPS=2 so preprocess + export fit in 250 GB.
- 63x predict is CPU-bound (resampling + compressing native-grid probabilities), so GPU utilization is low.
  If it is cancelled, resubmit the same command: `CONTINUE=1` skips finished cases.

## Baseline on nnU-Net master (`NNUNET_FLAVOR=master`, started 2026-11-30)

Goal: one nnU-Net. Check that master (`nnUNet_ssl/` @ ced6fd7, 2.9 dev, `env/nnssl.ext3`) reproduces the 2.8.1
baseline, then retrain the baseline on master. `NNUNET_FLAVOR=master` (in `nnunet_common.sh`) switches the same
sbatch scripts to the nnssl overlay, `datasets/derived/nnUNet_preprocessed_ssl` (identical ResEnc-L plans + splits, plus master's
`fg_sampling` store) and `metrics/nnunet/nnUNet_results_master`. Master writes `checkpoint_*.safetensors` and reads
2.8.1 `.pth`; the scripts accept either (`ckpt_file`). `nnUNetTrainer_ckpt10` is found via `nnUNet_extTrainer` as before.

1. **Option 1: 2.8.1 `checkpoint_final.pth` predicted by master** (EXP `fisbe501_resencL_f0_masterpred`):
   ```bash
   NNUNET_FLAVOR=master nnUNet_results=$PWD/metrics/nnunet/nnUNet_results EXP=fisbe501_resencL_f0_masterpred \
     CKPT=final sbatch --export=ALL sbatch/nnunet/nnunet_predict_sbatch.sh
   SPLIT=test EXP=fisbe501_resencL_f0_masterpred NAME=final_cc_t03 CKPT=final MODE=cc T_FG=0.3 T_C=0.5 MIN_CORE=0 \
     RM_LIST="1500 500 800" sbatch --dependency=afterok:<predict> --export=ALL sbatch/nnunet/nnunet_decode_eval_sbatch.sh
   # probabilities vs the 2.8.1 run: nnunet_work_folder/compare_npz.py --a <2.8.1 nnunet_out_final> --b <master one>
   ```
2. **Option 2: retrain on master** (EXP `fisbe501_resencL_f0_master`): same recipe (1 × L40S, ckpt10, ResEnc-L, fold 0,
   1000 epochs), `NNUNET_FLAVOR=master bash sbatch/nnunet/nnunet_submit_train.sh 5`, then the same val grid
   (`val_tune_grid.txt`) and the val-selected setting on test.

| Step | Job / status |
|---|---|
| Option 1 predict / decode-eval / compare | DONE 2026-11-30: 25248721 (L40S, 22 min) / 25248722 / 25248724. Probabilities: max abs diff ≤ 6.5e-3 (float16), mean ≤ 1.8e-8, fg flips at t 0.3 ≤ 5e-8 of voxels. Scores `final_cc_t03` **identical** to 2.8.1 at rm1500 (S 0.5924 mean / 0.5024 pooled, avF1 0.6285, FS 2, FM 7, nPred 26), rm500 and rm800 → master reproduces the baseline |
| Option 2 train chain, 1 × L40S | 25255345 (TIMEOUT, epochs 0–302) → 25255346 (12 h, to ~epoch 610), 137–139 s/epoch, GPU 98 %; pending 47/48/49 cancelled 2026-12-01 → `metrics/nnunet/nnUNet_results_master/.../fold_0` |
| Option 2 train chain, **2 × L40S DDP** from ~epoch 610 (speed-up; batch 2 = 1 per GPU, so the run is 1-GPU for epochs 0–~610 and DDP after) | DONE 2026-12-02 02:34: 25332836 (9 h 10 m incl. val exports; epochs 600–999 at 73 s/epoch median) → 25332837 (nothing left, 1 s). `validation_final` Dice neuron/contact/overlap 0.759 / 0.0015 / 0.000 (2.8.1: 0.760); `validation_best` 0.763 |
| Option 2 val grid (14 settings, afterok 25332837) | DONE 2026-12-02 (25332838_1-14, ~3.5 min each). rm1500 mean S: **best_cc_t04 0.3730** (top), final_cc_t03 0.3705; top 8 settings within 0.003 (2.8.1 run: final_cc_t03 0.4405). The whole gap is one val volume: VT033614-20171124_64_H5 0.613 → 0.267 (one extra merge, FM 0 → 1); the other 4 volumes are within ±0.01. Consistent with run-to-run noise (B1 repeat: ~0.08 S); unlike 2.8.1, `checkpoint_best` is usable here |
| Option 2 test (val-selected setting `best_cc_t04`, plus `final_cc_t03` for comparison with 2.8.1) | DONE 2026-12-02: predict best 25426948 / final 25426949 (22 min each) → decode-eval 25426950 / 25426951 → `metrics/nnunet/fisbe501_resencL_f0_master/test/`. Test S mean / pooled at rm1500: **`best_cc_t04` 0.6005 / 0.5171** (rm800 0.586, rm500 0.567; FS 1, FM 5); `final_cc_t03` 0.5817 / 0.4905 (rm800 0.575, rm500 0.566). 2.8.1 `final_cc_t03`: 0.5924 / 0.5024 (rm800 0.579, rm500 0.549; FS 2, FM 7). → **master training matches 2.8.1 within noise (±0.01 S on test)**; the val gap was one merge on one volume |
| Retire 2.8.1 (user OK 2026-12-02) | `nnunet_common.sh` is master-only (`NNUNET_FLAVOR` other than master → error); default EXP `fisbe501_resencL_f0_master`; `nnunet_env_install_sbatch.sh` removed (env = `sbatch/nnssl/nnssl_env_install_sbatch.sh`); `nnssl_prep_sbatch.sh` step 3 only checks the ssl copy. Deleted: `nnUNet/` (clean v2.8.1 clone), `env/nnunet.ext3` (27 GB), `datasets/derived/nnUNet_preprocessed` (11 GB; every file also in `nnUNet_preprocessed_ssl`) and the `fisbe/nnUNet_preprocessed` shim link. Kept: `metrics/nnunet/nnUNet_results` + `fisbe501_resencL_f0*` (2.8.1 results) |

## Next upgrades (after the first result)

1. Overlap-aware output: overlap voxels go to both neighbouring instances, written as layered channels.
2. Colour-aware merge of fragments across contact zones (MCFO chromaticity).
3. Skeleton Recall loss via `nnUNet_extTrainer`: upstream `skeleton-recall` plugin (needs nnunetv2 ≥ 2.8,
   plain classes, not regions). Do not install the stale local `Skeleton-Recall/` clone; it vendors nnunetv2 2.5.
4. `partly` data with an ignore label.
