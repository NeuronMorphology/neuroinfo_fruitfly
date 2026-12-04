# FISBe GT ceilings: the best score each sample can reach

2026-12-03. Job 25558461 (CPU, `cs`, 67 min). Results in `metrics/oracle/{val,test}/`.

## Question and short answer

*What is the highest FISBe score each sample can reach, measured by scoring the ground truth itself?*

- **The GT scored against itself gets S = 1.000 on every sample.** The metric has no built-in ceiling below 1, so
  that number says nothing.
- **Writing one label per voxel costs nothing.** Collapsing the GT to a single label map gives S = 0.998 on val and
  1.000 on test.
- **The real ceiling comes from the decoder.** Perfect nnU-Net predictions decoded with `cc` reach only
  **0.835** mean S on test (0.689 on val). With the `contact` decode they reach **0.958** on test (0.865 on val).
- **The nnU-Net baselines reach about 70 % of the `cc` ceiling.** That is 0.58–0.60 mean S on test against 0.835.

## Setup

**Data.** FISBe *completely*: 5 val and 7 test volumes, GT `volumes/gt_instances` (one channel per instance).

**Scoring.** `nnunet_work_folder/score_fisbe.py` makes the same `evalinstseg` call as PatchPerPix
`-d evaluate`. It uses clDice localisation, greedy assignment, FM / FS thresholds 0.1 / 0.05 and rm1500
(predicted labels of ≤ 1500 voxels are dropped). It reports two aggregates:
- **MEAN**: the mean of the per-volume scores.
- **POOLED**: the official FISBe aggregate, pooled over instances.

S = 0.5 · avF1 + 0.5 · C.

**Oracle variants.** Each one is a fake "prediction" built from the GT:

| Variant | Built by | What it measures |
|---|---|---|
| `gt` | the GT itself (`--pred-key volumes/gt_instances`), overlaps kept | sanity check |
| `flat` | `gt_oracle.py --flat-out`: one label per voxel, channel i becomes label i+1; a voxel in ≥ 2 instances goes to the smallest one | ceiling of any method that writes a single label map |
| `r1_cc` | Dataset501 targets (`build_label`, contact radius 1) as 0/1 probabilities → `decode_instances.py --mode cc` | ceiling of the `cc` decode |
| `r1_contact` | same targets → `--mode contact` (t_fg 0.5, t_c 0.5, min_core 20) | ceiling of the `contact` decode, Dataset501 |
| `r2_contact` | Dataset502 targets (contact radius 2) → `--mode contact` | ceiling of the `contact` decode, Dataset502 |

The val `r1_*` and `r2_contact` numbers match the earlier `make_oracle_npz.py` run (2026-11-20, in
`metrics/nnunet/oracle*/`) to 4 decimals. So the new tool reproduces the old one.

## Results

### Summary

S is given as mean / pooled. The other columns are means, except FS, FM and nPred, which are pooled counts.

**Test** (7 volumes, 34 GT neurons)

| Variant | S | avF1 | C | clDiceTP | tp | FS | FM | nPred / nGT |
|---|---|---|---|---|---|---|---|---|
| `gt` | 1.000 / 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 34 / 34 |
| `flat` | 1.000 / 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 34 / 34 |
| `r1_cc` | 0.835 / 0.771 | 0.842 | 0.828 | 0.935 | 0.844 | 3 | 9 | 28 / 34 |
| `r1_contact` | **0.958 / 0.950** | 0.934 | 0.982 | 0.975 | 1.000 | 4 | 0 | 39 / 34 |
| `r2_contact` | 0.943 / 0.922 | 0.906 | 0.980 | 0.971 | 1.000 | 6 | 0 | 43 / 34 |

**Val** (5 volumes, 21 GT neurons)

| Variant | S | avF1 | C | clDiceTP | tp | FS | FM | nPred / nGT |
|---|---|---|---|---|---|---|---|---|
| `gt` | 1.000 / 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 21 / 21 |
| `flat` | 0.998 / 0.997 | 1.000 | 0.997 | 0.998 | 1.000 | 1 | 1 | 21 / 21 |
| `r1_cc` | 0.689 / 0.671 | 0.685 | 0.694 | 0.899 | 0.701 | 1 | 7 | 17 / 21 |
| `r1_contact` | **0.865 / 0.812** | 0.762 | 0.967 | 0.975 | 0.943 | 9 | 0 | 37 / 21 |
| `r2_contact` | 0.860 / 0.806 | 0.764 | 0.956 | 0.972 | 0.943 | 9 | 0 | 36 / 21 |

### Per sample

Each cell is S. When the count is off, it is followed by (nPred; FS/FM).

**Test**

| Sample | nGT | `flat` | `r1_cc` | `r1_contact` | `r2_contact` |
|---|---|---|---|---|---|
| `JRC_SS04989-20160318_24_A2` | 3 | 1.000 | 0.999 | 0.999 | 0.999 |
| `R14A02-20180905_65_A6` | 7 | 0.999 | 0.580 (4; 0/3) | 0.926 (9; 1/0) | 0.824 (13; 3/0) |
| `R54A09-20181019_64_H1` | 1 | 1.000 | 0.995 | 0.995 | 0.995 |
| `VT011145-20171222_63_I1` | 9 | 1.000 | 0.680 (7; 1/3) | 0.963 (10; 1/0) | 0.961 (10; 1/0) |
| `VT027175-20171031_62_H3` | 3 | 1.000 | 0.908 (4; 1/0) | 0.908 (4; 1/0) | 0.908 (4; 1/0) |
| `VT027175-20171031_62_H4` | 6 | 1.000 | 0.695 (4; 1/3) | 0.926 (7; 1/0) | 0.925 (7; 1/0) |
| `VT050157-20171110_61_C1` | 5 | 1.000 | 0.988 | 0.988 | 0.988 |
| **MEAN** | 4.9 | **1.000** | **0.835** | **0.958** | **0.943** |
| **POOLED** | 34 | **1.000** | **0.771** | **0.950** | **0.922** |

**Val**

| Sample | nGT | `flat` | `r1_cc` | `r1_contact` | `r2_contact` |
|---|---|---|---|---|---|
| `R22C03-20180918_66_J2` | 2 | 1.000 | 0.999 | 0.999 | 0.999 |
| `VT012403-20171128_61_B2` | 5 | 1.000 | 0.633 (3; 0/2) | 0.884 (7; 1/0) | 0.881 (7; 1/0) |
| `VT033614-20171124_64_H1` | 4 | 1.000 | 0.892 (6; 1/0) | 0.892 (6; 1/0) | 0.892 (6; 1/0) |
| `VT033614-20171124_64_H5` | 3 | 0.999 | 0.322 (2; 0/2) | 0.865 (5; 0/0) | 0.865 (5; 0/0) |
| `VT041298-20171114_63_C3` | 7 | 0.992 (7; 1/1) | 0.601 (4; 0/3) | 0.683 (17; 7/0) | 0.663 (16; 7/0) |
| **MEAN** | 4.2 | **0.998** | **0.689** | **0.865** | **0.860** |
| **POOLED** | 21 | **0.997** | **0.671** | **0.812** | **0.806** |

### GT structure behind the numbers

These counts come from `volumes/gt_instances`. Their columns are:
- **Shared voxels**: voxels that belong to ≥ 2 instances.
- **Touching**: instances that touch a different instance face-to-face.
- **Multi-piece**: instances made of more than one 26-connected piece.
- **Extra pieces > 1500 vox**: pieces beyond the main one that are big enough to survive rm1500.

| Split | Sample | nGT | Shared voxels | Touching | Multi-piece | Extra pieces > 1500 vox |
|---|---|---|---|---|---|---|
| val | `R22C03_66_J2` | 2 | 0 | 0 | 1 | 0 |
| val | `VT012403_61_B2` | 5 | 198 | 3 | 1 | 0 |
| val | `VT033614_64_H1` | 4 | 0 | 0 | 2 | 2 |
| val | `VT033614_64_H5` | 3 | 729 | 3 | 3 | 1 |
| val | `VT041298_63_C3` | 7 | 3,533 | 4 | 5 | 0 |
| test | `JRC_SS04989_24_A2` | 3 | 0 | 0 | 1 | 0 |
| test | `R14A02_65_A6` | 7 | 677 | 5 | 4 | 0 |
| test | `R54A09_64_H1` | 1 | 0 | 0 | 1 | 0 |
| test | `VT011145_63_I1` | 9 | 111 | 4 | 6 | 1 |
| test | `VT027175_62_H3` | 3 | 0 | 0 | 2 | 1 |
| test | `VT027175_62_H4` | 6 | 0 | 5 | 4 | 0 |
| test | `VT050157_61_C1` | 5 | 0 | 0 | 3 | 0 |

The smallest GT instance in val + test has 2,261 voxels, so rm1500 never removes a whole GT neuron.

## Findings

1. **Scoring the GT against itself is uninformative.** `evalinstseg` accepts predictions stored one instance per
   channel, with overlaps. Identical masks give clDice = 1, and rm1500 removes nothing. So S = 1 on every sample.
   This only confirms the scorer is wired up correctly.

2. **A single label map costs nothing.** Shared voxels are rare (0–3,533 per volume), so collapsing the GT to one
   label per voxel loses at most 0.008 S. That only happens on val `VT041298_63_C3`, which has the most shared voxels (3,533). Assigning them
   costs 1 FS and 1 FM there. Every method in this repo
   writes a single label map, so the output format is not what limits any of them.

3. **The `cc` decode merges touching neurons.** This is the largest loss. In 6 of 12 volumes, neurons touch or
   overlap, and `cc` merges them: 9 false merges on test and 7 on val. Coverage drops to 0.83 on test and 0.69 on val.
   The worst case is `VT033614_64_H5` (S 0.322), where 3 neurons become 2 instances. `VT027175_62_H4` shows that
   touching alone is enough, without any shared voxels: 6 neurons become 4 instances.

4. **Some GT neurons are annotated in pieces, and connectivity-based decoding can't rejoin them.** 33 of 55
   instances have more than one 26-connected piece:
   - Most extra pieces are tiny (< 1500 voxels). rm1500 drops them, which costs a little coverage, for example
     C = 0.9975 on `R22C03_66_J2`.
   - 5 pieces are large enough to become separate instances, which cost precision:
     - `VT033614_64_H1`: 6 predicted for 4 GT, S 0.892 with every decoder.
     - `VT027175_62_H3`: one neuron in pieces of 22,094 and 13,569 voxels, S 0.908 with every decoder.
     - one piece each in `VT011145_63_I1` and `VT033614_64_H5`.

   No decoder that relabels by connectivity can recover these. Only a method that links pieces by shape or by
   learned instance identity could.

5. **A perfect `contact` decode fixes every merge but over-splits a little.** FM drops to 0, tp rises to 1.000 on
   test, and C to 0.98. The remaining loss is extra instances (39 predicted for 34 GT on test):
   - the GT pieces from finding 4;
   - neurons that the contact band cuts into several cores. The extreme case is `VT041298_63_C3` on val, with 17
     predicted for 7 GT and S 0.683.

6. **Contact radius 2 has a slightly lower ceiling than radius 1:** 0.943 vs 0.958 on test, and 0.860 vs 0.865 on
   val. Almost all of the test difference is `R14A02_65_A6`, which the wider band splits into 13 instances instead
   of 9. r = 2 was chosen for Dataset502 because the contact class should be easier to learn, so this is the cost of
   that choice when predictions are perfect.

7. **Val is a harder split than test.** The val ceilings are 0.17 below test for `cc` (0.689 vs 0.835) and 0.09
   below for `contact` (0.865 vs 0.958). The cause is two samples, `VT033614_64_H5` and `VT041298_63_C3`. So
   val-to-test gaps in model scores partly reflect the data. Compare models to the ceiling of the same split.

## Where the trained models stand

All rows are test, rm1500, S mean / pooled. Model rows come from `metrics/nnunet/<exp>/test/<setting>/eval_rm1500/`.

| Model / decode | S test | % of `cc` ceiling (mean / pooled) |
|---|---|---|
| Oracle `r1_cc` | 0.835 / 0.771 | 100 / 100 |
| Oracle `r1_contact` | 0.958 / 0.950 | — |
| nnU-Net 2.8.1 `fisbe501_resencL_f0`, `final_cc_t03` | 0.592 / 0.502 | 71 / 65 |
| nnU-Net master `fisbe501_resencL_f0_master`, `best_cc_t04` | 0.600 / 0.517 | 72 / 67 |
| nnU-Net master, `final_cc_t03` | 0.582 / 0.490 | 70 / 64 |
| nnU-Net 2.8.1, contact decode `final_ct_f04_c05_m100` | 0.567 / 0.453 | — |
| PPP `opexp5-e1.3-rm1500` @ 23000 | 0.305 / 0.303 | — (different decoder) |

**Network vs decoder.** Take master `best_cc_t04`. It loses 0.400 mean S relative to a perfect 1.0:
- 0.165 of that (41 %) is the `cc` decode's ceiling;
- the remaining 0.235 (59 %) is network error.

On val, 2.8.1 `final_cc_t03` reaches 0.441, which is 64 % of the val `cc` ceiling. That is in line with test.

**The `contact` ceiling is out of reach for now.** The trained models barely predict the contact class: the 2.8.1 run's pseudo
Dice for contact was 0.013 at epoch 1000, and the master retrain's `validation_final` Dice for contact is 0.0015
(see `nnunet_fisbe.md`). So their contact decodes score no better
than `cc`. A model that learns contacts could gain up to about 0.12 mean S on test.

**PPP's decoder has no measured ceiling here.** PPP decodes with patch-based affinities in `vote_instances`, not
`cc`, so its decoder ceiling was not measured. Only the `flat` ceiling (≈ 1.0) applies to it.

## Caveats

- Only rm1500 was run. The official `--app flylight` preset uses rm800; rerun with `RM_LIST="1500 800"` to get it.
- Only completely val and test were scored. Train (18 volumes) and the partly sets were not. `score_fisbe.py`
  hard-codes `partly=False`.
- The overlap rule for `flat` is a choice (smallest instance wins). Another rule would change only val
  `VT041298_63_C3`, by at most 0.008.
- With 0/1 probabilities, t_fg and t_c don't matter, but min_core does (20 here, the frozen val setting). A
  different min_core changes how much the `contact` decode over-splits.
- The touching counts use face adjacency. The decoder uses 26-connectivity, so it merges at least as many neurons as
  the table lists.
- 12 volumes is a small sample. One volume moves the val mean by up to 0.1.

## Reproduce

```bash
# from the repo root; CPU only, about 70 min, peak about 150 GB RSS at WORKERS=4
sbatch --account=torch_pr_61_tandon_priority sbatch/nnunet/nnunet_gt_oracle_sbatch.sh
# other splits / thresholds:
SPLITS=train RM_LIST="1500 800" sbatch --export=ALL --account=torch_pr_61_tandon_priority \
  sbatch/nnunet/nnunet_gt_oracle_sbatch.sh
```

Code:
- `nnunet_work_folder/gt_oracle.py` (tests in `tests/nnunet/test_gt_oracle.py`)
- `sbatch/nnunet/nnunet_gt_oracle_sbatch.sh`
- uses the existing `decode_instances.py`, `score_fisbe.py` and `collect_scores.py`

Outputs:
- `metrics/oracle/<split>/<variant>/eval_rm1500/fisbe_summary_rm1500.csv`
- `metrics/oracle/<split>/ranking_rm1500.csv`
- the oracle predictions themselves in `metrics/oracle/<split>/<variant>/pred/`
