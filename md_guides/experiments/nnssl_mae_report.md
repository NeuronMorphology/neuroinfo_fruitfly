# MAE pre-training for FISBe neuron segmentation: findings to 2026-12-04

2026-12-04. This covers the nnssl masked-autoencoder (MAE) experiments started 2026-11-21: 4 pre-training runs,
9 finetunes compared head to head (3 starting points × 3 repeats), and inference on unlabelled Himanshu 20x
volumes. Job-by-job history and commands are in `md_guides/nnssl/nnssl_fisbe.md`.

## Question and short answer

*Does MAE pre-training of the nnU-Net encoder on unlabelled light-microscopy volumes improve FISBe neuron instance
segmentation? Does it matter which unlabelled data the MAE sees?*

- **The curated 20x MAE is the best starting point so far, but its test gain is within noise.** On validation, all
  3 curated-MAE finetunes beat all 3 scratch finetunes (contact decode 0.439 vs 0.409 mean S; `cc` decode 0.441 vs
  0.345). On the 7-volume test set the gain is +0.03 (0.613 ± 0.020 vs 0.582 ± 0.052; `cc` 0.585 vs 0.559), with
  Welch t ≈ 1. With the contact decode, most of that gain comes from one test volume.
- **It makes runs more repeatable.** The test spread over 3 repeats is about 2.5× smaller than for scratch (SD 0.020
  vs 0.052). The scratch spread comes mostly from one bad repeat (rep2, 0.523).
- **A 4-hour finetune from the curated MAE matches the 1000-epoch baseline.** The baseline (about 40 GPU-hours)
  scores 0.592 test / 0.441 val with `cc`. The curated MAE (16.6 GPU-hours, shared by all its finetunes) plus one
  finetune (8.4 GPU-hours) scores 0.585 / 0.441 with `cc`, and 0.613 test with the contact decode.
- **The 3-channel MAE does not help.** Pre-trained on FISBe alone with the colour channels together, it scores 0.553
  test with the contact decode and 0.552 with `cc`, at or below scratch. On val it equals scratch with the contact
  decode.
- **How the 20x data is prepared matters more than adding it.** Run 2 (the same 500 20x volumes, 8-bit, native grid,
  about 4 % FISBe crops) did no better than FISBe-only Run 1. The curated run (12-bit, resampled to the FISBe grid,
  50/50 sampling) is the only MAE that clearly beat scratch on val. Runs 1 and 2 were finetuned with older recipes, so
  this comparison is indirect.
- **On unlabelled Himanshu volumes, MAE pre-training on a volume left no detectable trace.** On 20 volumes the MAE
  trained on and 20 it never saw, every no-ground-truth proxy differs between the MAE and scratch models by the same
  amount (Mann–Whitney p ≥ 0.36). The two models agree on only 62–71 % of neuron voxels (median Dice), so predictions
  on 20x data are unstable.
- **Contact prediction is still the weak point.** Contact voxel Dice stays ≤ 0.075 in every run. Perfect predictions
  decoded the same way would reach 0.943 test S ([FISBe GT ceilings](fisbe_gt_ceilings.md)).

## Setup

### Data

- **FISBe `completely`:** 30 volumes at 0.44 µm isotropic, 3 colour channels (MCFO), ground-truth neuron instances
  that may overlap. The split is FISBe's own: 18 train, 5 val (21 neurons) and 7 test (34 neurons). No run, MAE or
  finetune, trained on the val or test volumes.
- **`himanshu_20x_2k`:** 2000 split-GAL4 20x MCFO volumes (1268 brain, 732 VNC), no ground truth. They are stored
  8-bit (12-bit raw shifted right by 4) on the native grid, mostly 0.52 × 0.52 × 1.0 µm (some 0.59 µm). MAE Runs 2
  and 3 used the same 500 of them (317 brain, 183 VNC): 490 to train and 10 to validate. The list is
  `datasets/derived/nnssl_raw/Dataset602_FISBeMAE20x/selected_20x_volumes.tsv`.

### Pre-training (4 MAE runs)

**Shared settings:**
- **Method:** nnssl MAE. 75 % of each crop is hidden in 16³-voxel blocks and the network learns to reconstruct it.
  The loss is the mean squared error on hidden voxels only.
- **Network:** ResEnc-L U-Net, the same architecture as the finetunes.
- **Optimiser:** SGD, learning rate 1e-2, polynomial decay, 250 steps per epoch, L40S GPUs.
- **Normalisation:** each image is z-scored.
- **Validation:** loss is measured on the 5 FISBe val volumes, plus 10 20x volumes in Runs 2–3. The MAE does not
  train on them.

| Run | Data | Crops, batch, GPUs, epochs | Wall time, GPU-h | Recon. error* |
|---|---|---|---|---|
| **Run 1: FISBe only** (Dataset601) | 18 FISBe train volumes, each colour channel a separate 1-channel image (54 images) | 160³, batch 2, 1 GPU, 180 epochs (90k crops) | 3 h 55 m, 3.9 | 0.814 |
| **Run 2: + 500 20x, native grid** (Dataset602) | Run 1 + 490 himanshu 20x volumes (1470 images), 8-bit, native grid, crops drawn evenly per image (about 4 % FISBe) | 96 × 192 × 192, batch 8, 4 GPUs, 160 epochs (320k crops) | 4 h 01 m, 16.1 | 0.813 |
| **Curated 20x** (Dataset603, "Option 1") | same images as Run 2, but 20x re-decoded at 12-bit from the original `.h5j` and resampled to 0.44 µm; crops 50 % FISBe, 50 % 20x | 160³, batch 8, 4 GPUs, 160 epochs (320k crops) | 4 h 08 m, 16.6 | 0.803 |
| **3-channel** (Dataset604) | the 18 FISBe volumes of Run 1, each one 3-channel image | as Run 1; 3-channel input and output, same blocks hidden in all channels | 4 h 06 m, 4.1 | 0.722 |

\* `mae_recon_check.py`: MSE on foreground voxels of the val volumes divided by the MSE of predicting zero. Lower is
better. Each run is checked on its own crops, so this only shows that every MAE learned something.

### Finetuning (9 runs: 3 starting points × 3 repeats)

**Data:** Dataset502, the 23 FISBe train + val volumes with 3 channels. The model trains on 18 and validates on 5.
Each voxel has three overlapping region labels:
- neuron;
- contact: voxels where two neurons meet, widened by 2 voxels;
- overlap: voxels inside more than one neuron.

**Recipe `FISBeFT_sgdds_180ep`:** `_rep2` and `_rep3` are identical copies. nnU-Net does not fix seeds, so each is an
independent draw.
- **Network and crops:** nnU-Net (master) ResEnc-L, 128 × 224 × 256 crops, batch 2 (1 on each of 2 L40S).
- **Schedule:** 180 epochs × 250 steps (90k crops). Each run takes about 4.2 h, or 8.4 GPU-hours.
- **Loss:** Dice + cross-entropy, also applied at the lower decoder resolutions (deep supervision).
- **Optimiser:** SGD with Nesterov momentum 0.99 and weight decay 3e-5. The learning rate rises linearly over 18
  epochs, then decays polynomially. The whole network trains from the start.
- **Augmentation:** standard nnU-Net.

| Arm | Encoder starts from | Learning rate | Run folders (`metrics/nnssl/nnUNet_results/Dataset502_FISBeContactR2/`) |
|---|---|---|---|
| **Scratch** | random | 1e-2 | `FISBeFT_sgdds_180ep[_rep2/_rep3]__ptPlans_dynamic__FISBeMAE__from_scratch` |
| **Curated 20x MAE** | curated MAE encoder, 1-channel input layer copied to the 3 channels | 1e-3 | `…__ptPlans_dynamic__FISBeMAE20xCur` |
| **3-channel MAE** | 3-channel MAE encoder, loaded as is | 1e-3 | `…__ptPlans_dynamic__FISBeMAE3ch` |

The decoder always starts from random weights. The learning rates are nnU-Net's defaults for a pretrained vs a
scratch start, so the arms differ in learning rate as well as in the starting weights.

**Reference baseline:** nnU-Net ResEnc-L trained for 1000 epochs on Dataset501, which has contact labels of radius 1.
It ran on 1 L40S for about 40 h (`fisbe501_resencL_f0`).

### Evaluation

- **Metric:** FISBe S = ½ avF1 + ½ C (clDice coverage), from `evalinstseg`, the same call PatchPerPix uses. Predicted
  instances of ≤ 1500 voxels are dropped (rm1500). "Mean" is the average of per-volume S and is the main number here.
  "Pooled" is the official FISBe aggregate over instances.
- **Decodes** turn the predicted probabilities into instances (`nnunet_work_folder/decode_instances.py`):
  - **`cc t0.3`:** connected components of p_neuron > 0.3.
  - **contact `f0.4 c0.5 m100`:** foreground p_neuron > 0.4. Voxels with p_contact > 0.5 are removed, the remaining
    cores of ≥ 100 voxels are labelled, and each foreground component is flooded from its cores.
  - Both are fixed for every run. The contact setting was chosen on scratch run 1's validation grid, which slightly
    favours scratch on val.

## Results

### Pre-training curves

![MAE pre-training loss](../../metrics/nnssl/plots/pretrain_curves.png)

- Every run's training loss is still falling slowly at the end, so longer pre-training might help.
- Final losses (mean of the last 5 epochs, train / val):

  | Run | Train | Val |
  |---|---|---|
  | Run 1 | 0.834 | 0.828 |
  | Run 2 | 0.700 | 0.853 |
  | Curated 20x | 0.596 | 0.541 |
  | 3-channel | 0.773 | 0.813 |

- Each run validates on its own images with its own preprocessing, so loss levels cannot be compared across runs.
- In Run 2, validation loss stays well above training loss (0.853 vs 0.700). Its validation images are 15 FISBe and
  30 20x images. The cause was not investigated.

### Finetuning curves

![Finetuning curves](../../metrics/nnssl/plots/finetune_curves.png)

- **Neuron Dice:** the curated-MAE runs pull ahead of scratch from about epoch 60 and end about 0.03 higher (final
  smoothed estimate 0.759–0.765 vs 0.725–0.739). The 3-channel runs end in between (0.733–0.742).
- **Early epochs:** scratch learns faster in the first 25 epochs, as expected from its 10× learning rate.
- **Late losses:** in all 3 scratch runs, training and validation loss drop sharply after epoch 100–150 while contact
  and overlap Dice fall. The model may be giving up on the rare contact class. Scratch rep2, whose contact Dice
  collapsed, is also the worst scratch run on test.

### FISBe validation and test scores

![Val and test S per run](../../metrics/nnssl/plots/results_val_test.png)

S at rm1500, given as mean / pooled for test. Val Dice is the final full-volume validation (neuron / contact).

| Run | Val Dice | Val S `cc` | Val S contact | Test S `cc` | Test S contact |
|---|---|---|---|---|---|
| Scratch | 0.723 / 0.021 | 0.346 | 0.415 | 0.583 / 0.497 | 0.605 / 0.543 |
| Scratch rep2 | 0.728 / 0.005 | 0.338 | 0.403 | 0.514 / 0.454 | 0.523 / 0.470 |
| Scratch rep3 | 0.737 / 0.018 | 0.351 | 0.409 | 0.580 / 0.498 | 0.618 / 0.565 |
| Curated MAE | 0.751 / 0.075 | 0.436 | 0.430 | 0.601 / 0.515 | 0.604 / 0.534 |
| Curated MAE rep2 | 0.756 / 0.038 | 0.450 | 0.450 | 0.582 / 0.498 | **0.636 / 0.571** |
| Curated MAE rep3 | 0.752 / 0.012 | 0.438 | 0.437 | 0.571 / 0.506 | 0.598 / 0.559 |
| 3-channel MAE | 0.717 / 0.026 | 0.406 | 0.408 | 0.545 / 0.454 | 0.557 / 0.479 |
| 3-channel MAE rep2 | 0.725 / 0.015 | 0.424 | 0.422 | 0.572 / 0.491 | 0.563 / 0.474 |
| 3-channel MAE rep3 | 0.723 / 0.025 | 0.411 | 0.407 | 0.539 / 0.469 | 0.538 / 0.481 |
| 1000-epoch baseline (Dataset501) | 0.760 / – | 0.441 | 0.439 | 0.592 / 0.502 | 0.567 / 0.453 |

Per arm (mean ± SD over 3 repeats, mean S):

| Arm | Val `cc` | Val contact | Test `cc` | Test contact |
|---|---|---|---|---|
| Scratch | 0.345 ± 0.007 | 0.409 ± 0.006 | 0.559 ± 0.039 | 0.582 ± 0.052 |
| Curated 20x MAE | **0.441 ± 0.007** | **0.439 ± 0.010** | **0.585 ± 0.015** | **0.613 ± 0.020** |
| 3-channel MAE | 0.414 ± 0.009 | 0.412 ± 0.008 | 0.552 ± 0.018 | 0.553 ± 0.013 |

Curated MAE minus scratch (Welch t):
- val: `cc` +0.097 (t 17), contact +0.030 (t 4.4);
- test: `cc` +0.025 (t 1.1), contact +0.031 (t 0.95).

3-channel minus scratch:
- val: `cc` +0.069, contact +0.004;
- test: `cc` −0.007, contact −0.029.

**Where the test gain comes from** (per-volume S, averaged over the 3 repeats of each arm):

| Test volume | Scratch contact | Curated contact | Scratch `cc` | Curated `cc` |
|---|---|---|---|---|
| `JRC_SS04989_24_A2` | 0.815 | 0.842 | 0.817 | 0.831 |
| `R14A02_65_A6` | 0.468 | 0.484 | 0.469 | 0.499 |
| `R54A09_64_H1` | 0.866 | 0.895 | 0.867 | 0.897 |
| `VT011145_63_I1` | 0.524 | 0.519 | 0.268 | 0.297 |
| `VT027175_62_H3` | 0.320 | **0.508** | 0.426 | **0.519** |
| `VT027175_62_H4` | 0.586 | 0.588 | 0.579 | 0.595 |
| `VT050157_61_C1` | 0.495 | 0.453 | 0.486 | 0.454 |

- With the contact decode, `VT027175_62_H3` alone gives +0.027 of the +0.031 gain.
- With `cc`, 6 of 7 volumes improve a little and `VT050157_61_C1` gets worse.

### Unlabelled Himanshu 20x volumes: seen vs unseen by the MAE

**Setup.**
- **Volumes:** 40 `himanshu_20x_2k` volumes drawn with seed 0. Twenty (10 brain, 10 VNC) were in the curated MAE's
  training set ("seen") and twenty were never used ("unseen").
- **Models:** the best-val curated-MAE finetune (rep2) and the best-val scratch finetune (rep3). The scratch model
  never saw any 20x data, so it is the control.
- **Input:** 8-bit raw with its true voxel size; nnU-Net resamples to 0.44 µm internally. The MAE had seen the
  12-bit, resampled version of the "seen" volumes.
- **Decodes:** both, as above.

The list is `metrics/nnssl/himanshu_seen_unseen/selection.tsv`.

**Proxies.** There is no ground truth, so these measure behaviour, not accuracy.
- Uncertain share: 0.3 < p_neuron < 0.7.
- Neuron-sized instances: at least the FISBe rm1500 volume, 1500 × 0.44³ µm³ ≈ 470 native voxels.

![Seen vs unseen proxies](../../metrics/nnssl/himanshu_seen_unseen/seen_unseen_proxies.png)

Medians over 20 volumes each:

| Proxy | MAE, seen | Scratch, seen | MAE, unseen | Scratch, unseen |
|---|---|---|---|---|
| Neuron voxels (p > 0.5), % of volume | 0.06 % | 0.06 % | 0.07 % | 0.09 % |
| Uncertain share | 0.179 | 0.136 | 0.191 | 0.120 |
| Contact share of neuron voxels | 1.8 % | 0.9 % | 0.4 % | 0.1 % |
| Instances, contact decode (all sizes) | 1657 | 650 | 2982 | 1732 |
| Neuron-sized instances, contact decode | 4.5 | 6.5 | 6.0 | 7.5 |
| Voxels in neuron-sized instances | 90 % | 87 % | 76 % | 83 % |
| MAE vs scratch agreement (Dice of p > 0.5 masks) | 0.62 | | 0.71 | |

**Seen vs unseen: no difference.**
- For every proxy, the per-volume MAE − scratch difference is the same on seen and unseen volumes (Mann–Whitney p =
  0.36–0.86).
- Each model alone also scores the same on seen and unseen volumes.
- Some differences come from the volumes themselves rather than from MAE exposure. For example, both models predict
  more contact on the seen set.
- With 20 volumes per group, only large effects would show.

**MAE vs scratch, all 40 volumes:**
- The MAE model is less decisive: its uncertain share is higher on 27 of 40 volumes (median +0.024, Wilcoxon
  p = 0.02).
- It finds fewer neuron-sized instances with the contact decode on 21 of 40 volumes and more on 13 (median −1,
  p = 0.01).
- The two models agree on only 62–71 % of neuron voxels, and on some VNC volumes as little as 14–30 %. 20x
  predictions depend heavily on the training run.

**Viewing.** In the web viewer, pick dataset `himanshu_20x_2k`, then a sample from `selection.tsv`. Under
**Predictions**, choose folder `fisbe502_sgdds_mae20xcur_rep2` or `fisbe502_sgdds_scratch_rep3`; under **Decode**,
choose `final_cc_t03` or `final_ct_f04_c05_m100`.

## Earlier stages (for context)

| Stage | Finetune recipe and labels | Test S `cc` (mean / pooled) | What it showed |
|---|---|---|---|
| Run 1 MAE, 2026-11-22 | AdamW, 100 epochs, 1 GPU, Dataset501 | MAE 0.557 / 0.461 vs scratch 0.505 / 0.452 | MAE ahead, but one run each |
| Run 2 MAE, 2026-11-28 | same | 0.559 / 0.475 | adding 500 native-grid 20x volumes ≈ no change |
| Fix A, 2026-11-28 | SGD + deep supervision, 180 epochs, 2 GPUs, Dataset501 | Run 1 MAE 0.557 vs scratch 0.567 | a stronger recipe erased the MAE gain |
| Fix B, 2026-11-28 | same recipe, Dataset502 (contact radius 2) | Run 1 MAE 0.552; scratch 0.583 (contact 0.605) | wider contact labels make the contact decode worthwhile |
| Scratch repeat, 2026-11-29 | same | 0.514 (contact 0.523) | run-to-run test noise of about 0.08 S, larger than any effect, so switch to 3 vs 3 |

## Caveats

- **Small test set.** The test set has 7 volumes and 34 neurons. One volume moves the arm mean by up to 0.03, and
  repeats of the same recipe differ by up to 0.095 S.
- **Val is a selection set.** The val set (5 volumes) was used to pick the decode setting and the "best-val" models.
- **Learning rate differs by arm.** Scratch uses 1e-2 and MAE starts use 1e-3, so the MAE effect is not separated
  from the learning-rate effect. A scratch arm at 1e-3 was not run in this recipe.
- **Recipes differ for Runs 1–2.** Their finetunes used older recipes, so they are not on the head-to-head plots.
- **Himanshu proxies are not accuracy.** They show how the models behave, not whether they are right.

## Possible next steps

1. Run a scratch arm at learning rate 1e-3 (3 repeats). This separates the MAE effect from the learning rate.
2. Finetune Run 1's MAE 2 more times with this recipe. That gives a 3 vs 3 test of "curated 20x data vs FISBe only".
3. Pre-train the curated MAE longer, since its loss was still falling. Under the 2-GPU rule this means batch 4 and
   more wall time per epoch, or chained jobs.
4. Address contact recall, which every run lacks: for example, weight the contact loss or oversample contact voxels.
5. Label a few Himanshu volumes, so 20x data can be scored rather than proxied.

## Files

| What | Where |
|---|---|
| Training-curve plots and script | `metrics/nnssl/plots/{pretrain,finetune}_curves.png`, `plot_training_curves.py` |
| Val/test score plot and script | `metrics/nnssl/plots/results_val_test.png`, `plot_results.py` |
| Scores | `metrics/nnunet/<exp>/{val_tune,test}/<decode>/eval_rm1500/fisbe_summary_rm1500.csv` |
| Himanshu selection, proxies, plot, job ids | `metrics/nnssl/himanshu_seen_unseen/` (`selection.tsv`, `proxies.csv`, `analyze_seen_unseen.py`, `seen_unseen_proxies.png`, `jobs.txt`) |
| Himanshu predictions | `metrics/nnunet/{fisbe502_sgdds_mae20xcur_rep2,fisbe502_sgdds_scratch_rep3}/himanshu_20x_2k/` |
| MAE trainers | `nnssl-novabro/src/nnssl/training/nnsslTrainer/masked_image_modeling/FISBeMAETrainer.py` |
| Finetune trainer | `nnssl_work_folder/nnunet_trainers/FISBeFinetuneTrainer.py` |

`metrics/` is gitignored, so the plots, scripts and CSVs there are not in git.
