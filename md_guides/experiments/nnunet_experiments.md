# nnU-Net / nnssl experiments on FISBe: what each results folder is and why it was run

2026-12-18. This is a lookup guide to every folder in `metrics/nnunet/` and `metrics/oracle/`. These are the folders the web
viewer's **Predictions** picker lists. For each experiment it says how it was set up, why it was run, what came out
and what it led to. Job IDs, commands and full result tables stay in the guides listed under [Sources](#sources).

**Current baseline: `fisbe501_resencL_f0_master`.** It is stock nnU-Net (master code), trained for 1000 epochs. The
model is in `metrics/nnunet/nnUNet_results_master/Dataset501_FISBeCompletely/nnUNetTrainer_ckpt10__nnUNetResEncUNetLPlans__3d_fullres/fold_0/`.
To train a new one, see [`nnunet_fisbe.md`](../nnunet/nnunet_fisbe.md).

## How to read the names

Folder names follow the pattern `<labels>_<recipe>_<init>[_repN]`.

| Part | Meaning |
|---|---|
| `fisbe501` | Dataset501: FISBe `completely` with region labels neuron / contact / overlap. The contact band is 1 voxel wide |
| `fisbe502` | Dataset502: the same images, with the contact band widened to radius 2 |
| `resencL_f0` | Stock nnU-Net, ResEnc-L plans, fold 0 (the FISBe split: 18 train, 5 val), 1000 epochs |
| `ft` | Fine-tune recipe 1, `FISBeFT_100ep`: AdamW, 100 epochs, 1 GPU, no deep supervision |
| `sgdds` | Fine-tune recipe 2, `FISBeFT_sgdds_180ep`: SGD + deep supervision, 180 epochs, 2 GPUs, about 4.3 h |
| `scratch` | Random initial weights |
| `mae`, `mae20x`, `mae20xcur`, `mae3ch` | Encoder initialised from an nnssl MAE pre-training run (see §2, §3, §8, §9) |
| `_rep2`, `_rep3` | An identical repeat. nnU-Net does not fix seeds, so each repeat is an independent draw |

Each folder holds:
- `val_tune/<decode>/`: the decode grid on the 5 val volumes;
- `test/<decode>/`: the chosen decodes on the 7 test volumes;
- `<dataset>/<decode>/`: unlabelled sets, if any;
- `nnunet_out_<ckpt>/`: the raw probabilities.

The web picker lists each folder's test decodes plus its best val decode.

Decode names follow `<checkpoint>_<mode>_<params>`:
- **`final` / `best`:** `checkpoint_final` or `checkpoint_best`.
- **`cc_t03`:** 26-connected components of p_neuron > 0.3.
- **`ct_f04_c05_m100`:** the contact decode. Foreground is p_neuron > 0.4. Voxels with p_contact > 0.5 are removed,
  cores of at least 100 voxels are kept, and each foreground component is flooded from its cores.

**Scores** are FISBe S (½ avF1 + ½ clDice coverage) at rm1500, as the mean over volumes. The sections give
mean / pooled.

**Noise:** identical repeats differ by up to 0.095 S on test, so single-run differences of a few hundredths mean
little. With perfect network outputs, the decoders reach 0.835 (`cc`) and 0.958 (contact) on test (§10).

## Quick lookup

Test S is the mean over the 7 test volumes at rm1500:
- **`cc`:** `final_cc_t03`, the decode every run has.
- **Other:** the second decode run on test. Its name is given unless it is `final_ct_f04_c05_m100`.

Status values:
- **current:** use this one.
- **3 vs 3:** part of the latest head-to-head comparison (§8, §9).
- **earlier:** an older recipe or a single run whose question has been answered.
- **old code:** trained on the retired nnU-Net v2.8.1.
- **check:** a reproduction or control run only.
- **reference / models:** not a model's predictions.

| Folder | § | What it is | Test S `cc` | Test S other | Status |
|---|---|---|---|---|---|
| `fisbe501_resencL_f0_master` | 7 | Stock nnU-Net, 1000 epochs, retrained on nnU-Net master | 0.582 | 0.600 (`best_cc_t04`, the val pick) | **current** |
| `fisbe501_resencL_f0` | 1 | The same recipe on nnU-Net v2.8.1: the first baseline | 0.592 | 0.567 | old code |
| `fisbe501_resencL_f0_masterpred` | 7 | The v2.8.1 checkpoint predicted by master code | 0.592 | — | check |
| `fisbe501_mae_ft` | 2 | FISBe-only MAE → AdamW fine-tune, 100 epochs | 0.557 | — | earlier |
| `fisbe501_scratch_lr3e-4` | 2 | Scratch control for the row above, lr 3e-4 | 0.505 | 0.498 (`final_ct_f04_c03_m20`) | earlier |
| `fisbe501_scratch_lr1e-4` | 2 | Scratch control at lr 1e-4 (val only) | — | — | check |
| `fisbe501_mae20x_ft` | 3 | MAE on FISBe + 500 20x volumes → AdamW fine-tune | 0.559 | — | earlier |
| `fisbe501_stock100` | 4 | Stock nnU-Net, only 100 epochs | 0.522 | — | check |
| `fisbe501_sgdds_mae` | 4 | "A1": FISBe-only MAE → SGD+DS fine-tune, radius-1 labels | 0.557 | 0.566 (`final_ct_f05_c03_m20`) | earlier |
| `fisbe501_sgdds_scratch` | 4 | "A2": scratch → SGD+DS fine-tune, radius-1 labels | 0.567 | — | earlier |
| `fisbe502_sgdds_mae` | 5 | "B2": FISBe-only MAE → SGD+DS fine-tune, radius-2 labels | 0.552 | — | earlier |
| `fisbe502_sgdds_scratch` | 5 | "B1": scratch → SGD+DS fine-tune, radius-2 labels; scratch run 1 | 0.583 | 0.605 | 3 vs 3 |
| `fisbe502_sgdds_scratch_rep2` | 6 | Identical repeat of B1; scratch run 2 | 0.514 | 0.523 | 3 vs 3 |
| `fisbe502_sgdds_scratch_rep3` | 8 | Scratch run 3 | 0.580 | 0.618 | 3 vs 3 |
| `fisbe502_sgdds_mae20xcur` | 8 | Curated 20x MAE → B1 recipe, run 1 | 0.601 | 0.604 | 3 vs 3 |
| `fisbe502_sgdds_mae20xcur_rep2` | 8 | Curated 20x MAE → B1 recipe, run 2 | 0.582 | 0.636 | 3 vs 3 |
| `fisbe502_sgdds_mae20xcur_rep3` | 8 | Curated 20x MAE → B1 recipe, run 3 | 0.571 | 0.598 | 3 vs 3 |
| `fisbe502_sgdds_mae3ch` | 9 | 3-channel MAE → B1 recipe, run 1 | 0.545 | 0.557 | 3 vs 3 |
| `fisbe502_sgdds_mae3ch_rep2` | 9 | 3-channel MAE → B1 recipe, run 2 | 0.572 | 0.563 | 3 vs 3 |
| `fisbe502_sgdds_mae3ch_rep3` | 9 | 3-channel MAE → B1 recipe, run 3 | 0.539 | 0.538 | 3 vs 3 |
| `oracle` | 10 | Decodes of GT-derived probabilities, radius-1 labels, val only (hidden in the web) | — | — | reference |
| `oracle_r2` | 10 | The same with radius-2 labels (hidden in the web) | — | — | reference |
| `oracle_r3` | 10 | The same with radius-3 labels | — | — | reference |
| `nnUNet_results` | 10 | Checkpoints of the v2.8.1 runs | — | — | models |
| `nnUNet_results_master` | 10 | Checkpoints of the current baseline | — | — | models |
| `metrics/oracle/` (separate folder) | 10 | GT ceilings on val and test | — | — | reference |

Per-arm summary for §8–§9 (mean ± SD over 3 runs, test S):

| Arm | `cc` | Contact decode |
|---|---|---|
| Scratch | 0.559 ± 0.039 | 0.582 ± 0.052 |
| Curated 20x MAE | 0.585 ± 0.015 | 0.613 ± 0.020 |
| 3-channel MAE | 0.552 ± 0.018 | 0.553 ± 0.013 |

## The experiments, in order

### 1. First nnU-Net baseline (v2.8.1), 2026-11-20: `fisbe501_resencL_f0`

**Why.** To get an nnU-Net reference scored with the same FISBe metric as PatchPerPix, whose best test S was 0.3046.
- nnU-Net only does semantic segmentation.
- Its usual instance recipes break FISBe's 1–3-voxel neurites into many pieces. This covers nnU-Net's border–core
  recipe and the distance + watershed approach BiaPy uses. Even a perfect border–core prediction scores S ≈ 0.47 on
  easy test volumes.
- So the network predicts nested regions, and a separate decoder makes the instances.

**Setup.**
- **Data:** Dataset501 = FISBe `completely`, 3 channels, 0.44 µm isotropic, z-scored per image. Fold 0 is the FISBe
  split (18 train, 5 val). The 7 test volumes are only predicted, never trained on.
- **Labels** (three sigmoid outputs):
  - neuron: inside at least one GT neuron;
  - contact: a neuron voxel whose 26-neighbourhood touches a different neuron;
  - overlap: inside two or more neurons.
- **Model:** stock `nnUNetTrainer` with ResEnc-L plans, `3d_fullres`, patch 128×224×256, batch 2.
  - Training ran as `nnUNetTrainer_ckpt10`, which only saves a checkpoint every 10 epochs.
  - Schedule: 1000 epochs × 250 steps, SGD lr 1e-2 with poly decay.
  - Loss: Dice + BCE with deep supervision.
  - Compute: 1 L40S, about 40 h, run as a chain of 12 h jobs.
- **Decode:** 14 decode settings were scored on val (`nnunet_work_folder/val_tune_grid.txt`). The best one was frozen
  for test.

**Outcome.**
- **Scores:** val best `final_cc_t03` 0.441. Test 0.592 mean / 0.502 pooled, about twice PatchPerPix.
- **Contact head:** neuron Dice was 0.760, but the contact head was never learned (Dice ≈ 0.002). So the contact decode
  does not help this model: test 0.567 with `final_ct_f04_c05_m100`. That decode was added later to compare like for
  like with B1 (§5).
- **Checkpoint:** `checkpoint_best` scored far lower on val (≤ 0.271), so `final` is used.

**Extra subfolders.** These hold inference on the old Himanshu sets (2026-11-24), with no GT:
- `himanshu_r044` and `himanshu_20x`: decoded with `final_cc_t03`.
- `himanshu` (63x): probabilities only.

Those datasets were deleted on 2026-12-04, so the web viewer no longer lists these leaves.

**Led to.** This is the reference every later run is compared to. It also raised the MAE question (§2).

**Model.** `metrics/nnunet/nnUNet_results/Dataset501_FISBeCompletely/nnUNetTrainer_ckpt10__nnUNetResEncUNetLPlans__3d_fullres/fold_0/` (`.pth`).

### 2. MAE round 1, 2026-11-21: `fisbe501_mae_ft`, `fisbe501_scratch_lr3e-4`, `fisbe501_scratch_lr1e-4`

**Why.** FISBe has only 18 labelled training volumes, while unlabelled MCFO data is plentiful. The question was
whether masked-autoencoder (MAE) pre-training of the encoder helps. The user's constraint was one job of at most 5 h
per run.

**Setup.**
- **MAE pre-training** (nnssl, Dataset601):
  - Data: the 18 FISBe train volumes with no labels. Each colour channel is a separate 1-channel image (54 images).
    The 5 val volumes are used only for the val loss.
  - Task: 75 % of each crop is hidden in 16³ blocks and reconstructed.
  - Network and schedule: ResEnc-L, 160³ crops, 180 epochs, 1 L40S, 3 h 55 m.
- **Fine-tune** (nnU-Net master `nnUNetv2_train_pretrained`, on Dataset501 with the baseline's plans):
  - Initialisation: the encoder comes from the MAE, with its 1-channel input layer copied to the 3 channels. The
    decoder starts random.
  - Recipe `FISBeFT_100ep`: AdamW, warm-up then poly decay, no deep supervision, 100 epochs, 1 L40S, about 4.2 h.
  - Learning rates: lr 1e-4 for the MAE arm. The scratch arm (same trainer, `--from_scratch`) used lr 3e-4.
- **`fisbe501_scratch_lr1e-4`:** this was the first "MAE" fine-tune. It silently skipped loading the MAE weights,
  because a fresh start with `--c` disables them. It was kept as a second scratch control at lr 1e-4 and only scored
  on val.

**Outcome.** Test `cc`: MAE 0.557 vs scratch 0.505. Val `cc`: 0.369 vs 0.347 (lr 3e-4) / 0.336 (lr 1e-4). The MAE
was ahead, but this was one run each, and both scored below the 1000-epoch baseline (0.592).

**Led to.** Two follow-ups: more unlabelled data (§3) and a stronger fine-tune recipe (§4).

**Models.**
- Fine-tunes: `metrics/nnssl/nnUNet_results/Dataset501_FISBeCompletely/FISBeFT_100ep__ptPlans_dynamic__FISBeMAE{,__from_scratch}__3d_fullres`, plus `…__FISBeMAE__3d_fullres_noMAE_lr1e-4`.
- MAE: `metrics/nnssl/nnssl_results/Dataset601_FISBeCompletelyMAE/`.

### 3. MAE round 2, adding 500 Himanshu 20x volumes, 2026-11-23: `fisbe501_mae20x_ft`

**Why.** Run 1's MAE saw only 18 volumes. The question was whether a much larger unlabelled set helps.

**Setup.**
- **MAE data** (Dataset602): Run 1's images plus 500 `himanshu_20x_2k` volumes (317 brain, 183 VNC; 490 train, 10
  val).
  - The 20x volumes were stored 8-bit on their native grid, mostly 0.52 × 0.52 × 1.0 µm.
  - Crops were drawn evenly per image, so only about 4 % came from FISBe.
- **MAE schedule:** 96 × 192 × 192 crops (20x stacks are thin), batch 8 on 4 GPUs, 160 epochs, 4 h.
- **Fine-tune:** as in round 1 (`FISBeFT_100ep`, AdamW).

**Outcome.** Test `cc` 0.559 / 0.475, vs Run 1 0.557 / 0.461. The extra data, prepared this way, gave no gain.

**Led to.** A hypothesis tested in §8: the problem was the preparation (8-bit, native grid, little FISBe in the mix).

**Model.** `metrics/nnssl/nnUNet_results/Dataset501_FISBeCompletely/FISBeFT_100ep__ptPlans_dynamic__FISBeMAE20x__3d_fullres`.

### 4. Fix A, a stronger fine-tune recipe, 2026-11-28: `fisbe501_stock100`, `fisbe501_sgdds_mae` (A1), `fisbe501_sgdds_scratch` (A2)

**Why.** Every fine-tune of at most 5 h scored below the 1000-epoch baseline. The AdamW recipe had no deep supervision
and used a different optimiser from stock nnU-Net, so part of the gap could come from the recipe rather than the
training length. `fisbe501_stock100` answers a plainer question: how good is stock nnU-Net after only 100 epochs?

**Setup.**
- **Recipe `FISBeFT_sgdds_180ep`:** nnU-Net's pretrained trainer, switched to:
  - SGD (Nesterov 0.99);
  - deep supervision on;
  - learning rate: 10 % linear warm-up, then poly decay; lr 1e-3 from an MAE start, 1e-2 from scratch;
  - 180 epochs on 2 L40S (DDP, batch 1 per GPU), about 4.3 h.
- **A1** starts from the Run 1 MAE encoder. **A2** starts from scratch. Both train on Dataset501 (radius-1 labels).
- **`fisbe501_stock100`:** stock `nnUNetTrainer_100epochs` from scratch, nnU-Net v2.8.1, 1 GPU, 4.5 h.

**Outcome.**
- Test `cc`: stock100 0.522, A1 0.557, A2 0.567. A1 with its val-best contact decode: 0.566.
- The stronger recipe lifted scratch from 0.505 to 0.567 and erased the MAE's advantage.

**Led to.** SGD + deep supervision became the standard fine-tune recipe. Fix B ran alongside (§5).

**Models.**
- A1 / A2: `metrics/nnssl/nnUNet_results/Dataset501_FISBeCompletely/FISBeFT_sgdds_180ep__ptPlans_dynamic__FISBeMAE{,__from_scratch}__3d_fullres`.
- stock100: `metrics/nnunet/nnUNet_results/Dataset501_FISBeCompletely/nnUNetTrainer_100epochs__nnUNetResEncUNetLPlans__3d_fullres`.

### 5. Fix B, wider contact labels, 2026-11-28: `fisbe502_sgdds_scratch` (B1), `fisbe502_sgdds_mae` (B2)

**Why.** The contact decode is how touching neurons get split. With perfect inputs it reaches 0.865 on val vs 0.689 for
`cc`. But the 1-voxel contact band was too thin to learn: contact Dice was about 0.01–0.02 in every run. A wider band
should be learnable without lowering the ceiling much.

**Setup.**
- **Labels:** Dataset502 has Dataset501's images with the contact band at radius 2 (`fisbe_to_nnunet.py
  --contact-radius 2`).
- **Why radius 2:** it was picked by decoding GT-derived probabilities on val (r1 0.865, r2 0.860, r3 0.826).
- **Recipe:** `sgdds`, as in Fix A. B1 starts from scratch; B2 from the Run 1 MAE.
- **Decode grid:** a new 12-setting val grid with more contact settings (`nnunet_work_folder/val_tune_grid_contact.txt`).

**Outcome.**
- B1 with its val-picked contact decode `final_ct_f04_c05_m100` scored 0.605 / 0.543 on test. It was the first run
  of at most 5 h to beat the baseline, and the first where the contact decode helped on test, even though contact
  voxel Dice stayed about 0.02.
- B2 scored 0.552.

**Led to.** A check of whether B1 was real (§6). `final_ct_f04_c05_m100` became the fixed contact decode for every
later run.

**Models.** `metrics/nnssl/nnUNet_results/Dataset502_FISBeContactR2/FISBeFT_sgdds_180ep__ptPlans_dynamic__FISBeMAE{__from_scratch,}__3d_fullres`.

### 6. B1 repeat, 2026-11-28: `fisbe502_sgdds_scratch_rep2`

**Why.** B1's win came from one run on 7 test volumes. It needed an exact repeat before anything was built on it.

**Setup.** Identical to B1. The trainer alias `FISBeFT_sgdds_180ep_rep2` only gives it a separate folder. Same frozen
decodes.

**Outcome.** Test 0.523 (contact) / 0.514 (`cc`), vs B1's 0.605 / 0.583. B1 was not confirmed: run-to-run noise
(about 0.08 S) is larger than every effect measured so far.

**Led to.** From then on, comparisons use 3 runs per arm with fixed decodes (§8, §9).

### 7. Moving to one nnU-Net code base (master), 2026-11-30 to 12-02: `fisbe501_resencL_f0_masterpred`, `fisbe501_resencL_f0_master`

**Why.** The baseline ran on nnU-Net v2.8.1, but every fine-tune ran on nnU-Net master (`nnUNet_ssl/`), which nnssl
needs. Keeping a single install meant showing that master reproduces the baseline.

**Setup.**
- **`…_masterpred` (Option 1):** the v2.8.1 `checkpoint_final` predicted by master code. This tests inference only.
- **`…_master` (Option 2):** the baseline retrained on master with the same recipe (ckpt10, ResEnc-L, 1000 epochs).
  - Compute: 1 L40S for epochs 0 to about 610, then 2 L40S with DDP.
  - Decode: the same 14-setting val grid.

**Outcome.**
- **masterpred:** scores identical to v2.8.1 (0.592 / 0.502).
- **Retrain, val:** 0.373 vs v2.8.1's 0.441. The gap is one extra merge on one volume.
- **Retrain, test:** `best_cc_t04` (the val pick) 0.600 / 0.517; `final_cc_t03` 0.582 / 0.490. This matches v2.8.1
  within noise.

**Led to.** The v2.8.1 code, env and preprocessed data were deleted. `fisbe501_resencL_f0_master` is the current
baseline, and `sbatch/nnunet/` runs master only.

**Model.** `metrics/nnunet/nnUNet_results_master/…/fold_0` (`.safetensors`).

### 8. Curated 20x MAE, 3 runs vs 3 scratch runs ("Option 1"), 2026-12-02: `fisbe502_sgdds_mae20xcur`, `fisbe502_sgdds_mae20xcur_rep2`, `fisbe502_sgdds_mae20xcur_rep3`, `fisbe502_sgdds_scratch_rep3`

**Why.** Round 2 (§3) added 20x data with no effect. Before giving up on unlabelled data, the preparation was fixed,
and the comparison used enough repeats to see through the noise found in §6.

**Setup.**
- **MAE data** (Dataset603, "curated"): the same 500 20x volumes, prepared differently:
  - re-decoded at 12-bit from the original `.h5j`;
  - resampled to 0.44 µm (the FISBe grid);
  - crops sampled 50 % FISBe, 50 % 20x.
- **MAE schedule:** 160³ crops, batch 8 on 4 GPUs, 160 epochs, 4 h.
- **Comparison:** 3 fine-tunes with the B1 recipe on Dataset502 (`sgdds`, lr 1e-3), against 3 scratch runs: B1, B1
  rep2 and the new `fisbe502_sgdds_scratch_rep3`. All use the same fixed decodes (`final_cc_t03`,
  `final_ct_f04_c05_m100`).

**Outcome.**
- **Val:** all 3 MAE runs beat all 3 scratch runs (contact decode 0.439 vs 0.409 mean S).
- **Test, contact decode:** 0.613 ± 0.020 vs scratch 0.582 ± 0.052. With `cc`: 0.585 vs 0.559.
  - The gain (+0.03) is within noise (Welch t ≈ 1), and most of it comes from one test volume.
  - The spread is about 2.5× smaller than scratch's.
- **Cost:** a 4 h fine-tune from this MAE (plus the shared 4 h MAE run) matches the 1000-epoch baseline.

**Extra subfolders.** `fisbe502_sgdds_mae20xcur_rep2` and `fisbe502_sgdds_scratch_rep3` contain `himanshu_20x_2k/`:
20 volumes the MAE saw and 20 it did not, with no GT. The MAE left no detectable trace on the volumes it had seen.
`himanshu_20x_2k` was deleted on 2026-12-04, so the web viewer no longer lists these leaves.

**Led to.** This is the best starting point so far. The open follow-ups are under [Open questions](#open-questions).

**Models.** `metrics/nnssl/nnUNet_results/Dataset502_FISBeContactR2/FISBeFT_sgdds_180ep{,_rep2,_rep3}__ptPlans_dynamic__FISBeMAE20xCur__3d_fullres` and
`…/FISBeFT_sgdds_180ep_rep3__ptPlans_dynamic__FISBeMAE__from_scratch__3d_fullres`.

### 9. 3-channel MAE, 3 runs, 2026-12-03: `fisbe502_sgdds_mae3ch`, `fisbe502_sgdds_mae3ch_rep2`, `fisbe502_sgdds_mae3ch_rep3`

**Why.** nnssl is single-channel, so every earlier MAE saw each colour channel separately. MCFO colour is what tells
neighbouring neurons apart, so an encoder that sees all 3 channels together might learn more useful features.

**Setup.**
- **MAE data** (Dataset604): Run 1's 18 FISBe volumes as 3-channel images, with the same blocks hidden in all channels.
- **MAE schedule:** otherwise Run 1's recipe (160³ crops, batch 2, 180 epochs, 1 L40S, 4 h). It needed patches to
  the nnssl fork.
- **Comparison:** 3 fine-tunes with the B1 recipe (lr 1e-3) and the same decodes, compared with the scratch and
  curated arms of §8.

**Outcome.** Test: 0.553 ± 0.013 with the contact decode, 0.552 with `cc`. That is at or below scratch. On val it
equals scratch with the contact decode. It did not help.

**Led to.** Colour in the MAE was set aside. A clean 1-channel vs 3-channel comparison on FISBe-only data would need
2 more B2 repeats; that was deferred.

**Models.** `metrics/nnssl/nnUNet_results/Dataset502_FISBeContactR2/FISBeFT_sgdds_180ep{,_rep2,_rep3}__ptPlans_dynamic__FISBeMAE3ch__3d_fullres`.

### 10. Reference folders (not model predictions)

| Folder | What it is | Why it exists |
|---|---|---|
| `metrics/oracle/{val,test}/<variant>` | GT ceilings (2026-12-03): probabilities built from the GT and decoded like a model's. Variants: `gt` (the GT itself, S = 1), `flat` (one label per voxel), `r1_cc`, `r1_contact`, `r2_contact`. `npz_r1` / `npz_r2` are the inputs | To separate network error from decoder limits. Test mean S: `r1_cc` 0.835, `r1_contact` 0.958, `r2_contact` 0.943. See [`fisbe_gt_ceilings.md`](fisbe_gt_ceilings.md) |
| `metrics/nnunet/oracle` | Val-only oracle for radius-1 labels (2026-11-20): `oracle_cc` 0.689, `oracle_contact` 0.865 | Checked that the decoders work before any training. Hidden in the web, because `metrics/oracle` reproduces it |
| `metrics/nnunet/oracle_r2`, `metrics/nnunet/oracle_r3` | The same for contact radius 2 / 3: 0.860 / 0.826 | Picked radius 2 for Fix B (§5). `oracle_r2` is hidden in the web |
| `metrics/nnunet/nnUNet_results` | Checkpoints of the v2.8.1 runs: the first baseline, stock100 and a 5-epoch speed benchmark | Kept so those runs can still predict |
| `metrics/nnunet/nnUNet_results_master` | Checkpoints of the current baseline | The model behind `fisbe501_resencL_f0_master` |

Fine-tuned models live in `metrics/nnssl/nnUNet_results/`, and MAE checkpoints in `metrics/nnssl/nnssl_results/`.

## Open questions

These come from the next steps in [`nnssl_mae_report.md`](nnssl_mae_report.md#possible-next-steps):
- **Weights or learning rate?** The MAE arms fine-tune at lr 1e-3 and scratch at 1e-2, so the MAE effect is mixed up
  with the learning rate. A scratch arm at lr 1e-3 would separate them.
- **Curated 20x data vs FISBe-only MAE?** The FISBe-only MAE has only one run with the current recipe (B2, §5).
- **Contact is still not learned.** Contact Dice is ≤ 0.075 in every run, while the contact decode's ceiling is 0.958.

## Sources

| Guide | Covers |
|---|---|
| [`nnunet_fisbe.md`](../nnunet/nnunet_fisbe.md) | Baseline method, commands, the move to master, job IDs |
| [`nnssl_fisbe.md`](../nnssl/nnssl_fisbe.md) | MAE and fine-tune runs, Fix A / B, B1 repeat, Option 1, 3-channel pilot, job IDs |
| [`nnssl_mae_report.md`](nnssl_mae_report.md) | Findings and full tables for the 3 vs 3 comparison, training curves, Himanshu seen / unseen |
| [`fisbe_gt_ceilings.md`](fisbe_gt_ceilings.md) | Oracle ceilings per sample |

Scores: `metrics/nnunet/<folder>/{val_tune,test}/<decode>/eval_rm1500/fisbe_summary_rm1500.csv`; val rankings:
`metrics/nnunet/<folder>/val_tune/ranking_rm1500.csv`.
