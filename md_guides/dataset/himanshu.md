# Himanshu dataset (split-line MCFO, no GT)

Last updated 2026-12-04.

> **Deleted 2026-12-04 (MAE clean slate).** Every set on this page (`himanshu`, `himanshu_20x`, `himanshu_r044`,
> `himanshu_20x_2k`, `mcfo20x_vnc_1k`, `mcfo20x_brain_1k`) was removed from `datasets/flylight/`, with their h5j
> downloads. This page stays as the record of how they were built (configs in `data_download_methods/configs/`).
> The current FlyLight sets are in [`flylight_mae_sets.md`](flylight_mae_sets.md).

A test-only set for PatchPerPix inference: MCFO images of 20 Janelia split-GAL4 lines,
taken from each line's **own** MCFO samples on the public FlyLight S3 bucket
(`s3://janelia-flylight-imagery`, anonymous). There is no ground truth, so the set has no
`gt_instances` and no evaluate step. How to run inference is in the generic runbook
[`md_guides/ppp/ppp_new_dataset_inference.md`](../ppp/ppp_new_dataset_inference.md); this page
records what the dataset is and how it was built.

Since 2026-12-01 every set here is built with **`flylight-mcfo`** (submodule `flylight-mcfo/`, one YAML
config per set in `data_download_methods/configs/`, receipts in `data_download_methods/receipts/`; see §4).

---

## 1. Datasets on disk

| Name | Path | Samples (volumes) | Source images | Bit depth (`volumes/raw`) | Voxel size (x × y × z µm) | Lines | Used by |
|---|---|---|---|---|---|---|---|
| **`himanshu_20x_2k`** | `datasets/flylight/himanshu_20x_2k/test` (688 GB, 90k files) | **2000**: 1268 brain / 732 VNC (f brain 1140, m brain 128, f VNC 221, m VNC 511) | 20x unaligned h5j, native grid; chunks (1, ≤128, 512, 512) | **8 bit**: uint8 `min(raw >> 4, 255)` | 0.52 × 0.52 × 1.0 (71 at 0.59, 1 at 1.04) | first 2000 eLife Adult lines with a 3-colour 20x image (§7) | not run yet |
| `mcfo20x_vnc_1k`, `mcfo20x_brain_1k` | `datasets/flylight/<name>/test` (VNC 265 GB / 165k files, brain 352 GB / 150k files) | **1000** each: VNC 202 f / 798 m; brain 973 f / 27 m | as `himanshu_20x_2k`, chunks (1,128,256,256) | **8 bit**, as `himanshu_20x_2k` | as `himanshu_20x_2k` | SS lines outside the eLife CSV, disjoint VNC / brain (§8) | not run yet |
| **`himanshu_20x`** (current) | `datasets/flylight/himanshu_20x/test` (7.0 GB) | **20**: 5 per sex × area cell (§3) | 20x unaligned h5j, native grid | **12 bit**: uint16 0–4095, lossless | 0.52 × 0.52 × 1.0 (SS47398: 0.59 × 0.59 × 1.0) | current list (§3) | inference not run yet |
| `himanshu` | `datasets/flylight/himanshu/test` (46 GB) | **20**: 5 per sex × area cell | 63x unaligned h5j, native grid | **12 bit**: uint16 0–4095, lossless | 0.19 × 0.19 × 0.38 | **old** list: f_brain = SS00043 SS00078 SS00090 SS00098 SS00191 | source of `himanshu_r044` |
| `himanshu_r044` | `datasets/flylight/himanshu_r044/test` (7.2 GB) | **20**: the `himanshu` volumes | `himanshu` resampled (old `resample_himanshu_zarr.py`; now `convert.voxel_size_um: 0.44`) | **12 bit**: uint16 0–4095, linear-interpolated and rounded to integers | 0.44 isotropic (FISBe) | old list | `metrics/ppp/himanshu-e1.3-rm1500` (EXP 1.3 @ 23000, rm1500-filtered) |
| *`completely`* (FISBe v1.0, **reference only**, has GT) | `datasets/fisbe/completely/{train,val,test}` (7.0 GB) | **30**: 18 train / 5 val / 7 test | FISBe Zenodo zarrs (fully labelled; `gt_instances` + PPP's `gt_*_rm_5`, `gt_numinst`); 3 × 345–431 × 680–1058 × 680–911, chunks mostly (3, 64, 64, 64) | **12 bit**: uint16 0–4095; no `raw_normalized` at present (deleted 2026-11-20, PPP prep rebuilds it) | 0.44 isotropic (FISBe paper §2.1; the zarrs carry no spacing attr) | 20 lines: 13 VT, 6 R, 1 split (`JRC_SS04989`); 1–4 flies per line | training / val / test of every model here (PPP, nnU-Net Dataset501–503); train + val also in the nnssl MAE sets (Dataset601–604) |

**Samples.** One sample is one zarr: one fly's 3-channel MCFO stack. In the Himanshu / FlyLight sets there is one
image per line, and every set has only a `test/` split and no GT. The FISBe `completely` row is there for
comparison: it is the labelled set the models are trained and scored on, and its catalog entry is `datasets/README.md`. The counts above are the zarrs on disk on 2026-12-04, with no `.zarr.partial` left over.
Each `manifest.csv` has the same number of rows. The sex and area of the 20x sets come from the volume names.
The 63x sets are counted by the §3 cell of each line, because their names give the 63x tile
(`central`, `ventral`, `vnc`, …) rather than the area.

**Bit depth.** The FlyLight h5j stacks hold the microscope's 12-bit values (0–4095). The 12-bit sets store
them unchanged in uint16. The three 8-bit sets keep only the top 8 bits to save disk: steps of 16 counts, and
raw < 16 becomes 0. Their 12-bit sources are still in `downloads/` as h5j; nnssl Dataset603 re-decodes the
`himanshu_20x_2k` picks from them. In every set, `volumes/raw_normalized` (float16, `clip(raw, 0, 1500) / 1500`,
the array PPP reads) is computed from the 12-bit data, so it has all 1501 levels in the 8-bit sets too.
These sets were built before `flylight-mcfo`, so they have no `bits` attr. The 8-bit sets instead carry
`raw_u8_shift = 4`. New builds set the depth with `convert.bits` (8 / 12 / 16, §4).
FISBe `completely` has the same 12-bit range in uint16, so it matches the 12-bit Himanshu sets.
Checked 2026-12-04 on 2–3 volumes per set: uint16 maxima ≤ 4095, uint8 maxima 255, and up to 1501 distinct
`raw_normalized` values. FISBe was checked on all 30 full volumes: maxima 4040–4095, with no voxel above 4095.

Each zarr has a sidecar `manifest.csv` in its `test/` dir. The download manifests of the builds before
2026-12-01 are in `downloads/`: `mcfo_manifest_20x.tsv` (current) and `mcfo_manifest.tsv` (the 63x set, old list).
Builds with `flylight-mcfo` write receipts to `data_download_methods/receipts/{choosing,downloaded,converted}/`.
All three names are in `KNOWN_DATASETS` (`PatchPerPix-novabro/experiments/run_ppp.py`) and have a data
overlay `configs/data/datasets_test_<name>.toml`. The web viewer lists every set here
on its own (disk scan; press **Refresh** in the sidebar after a build).

The 15 lines outside the f_brain cell are the same flies (same slide code) in all three datasets.
Rebuilding the 63x set now (`OBJECTIVE=63x NAME=himanshu`) would use the current list, so its
f_brain cell would change too.

---

## 2. Zarr contract

| Item | Value |
|---|---|
| Path | `datasets/flylight/<name>/test/<stem>.zarr`, `<stem>` = h5j name minus `_stack.h5j` (e.g. `SS02195-20160603_20_E3-f-20x-brain-Split_GAL4-unaligned`) |
| `volumes/raw` | uint16, CZYX, exactly 3 channels (the 3 MCFO signal channels; the reference channel is dropped), chunks (1, 64, 64, 64), Blosc zstd. **`himanshu_20x_2k`:** uint8 `min(raw >> 4, 255)` (root attr `raw_u8_shift = 4`), chunks (1, 128, 128, 128) at build, rechunked in place to (1, ≤128, 512, 512) on 2026-11-29 (`data_download_methods/rechunk_zarr.py`, job 25099768: 1,227,280 → 90,080 files) |
| `volumes/raw_normalized` | float16, `clip(raw, 0, 1500) / 1500` (lossless for the 1500 levels), always from the 12-bit data (also for the uint8-raw set) |
| Root attrs | `voxel_size_um` [vx, vy, vz] (from the h5j `voxel_size` attr), `publishing_name`, `image_id`, `release`, `slide_code`, `objective`, `area`, `stack`, `source_s3_key`, `voxel_size_source`, `alignment_space`. `flylight-mcfo` adds `sex`, `bits`, `raw_value_max`, `normalization` (method + parameters) and, when it resamples, `source_voxel_size_um`, `effective_voxel_size_um`, `source_shape`, `resampled_from`, `resample_method` |

There is no resampling: each volume keeps the shape of its unaligned stack
(20x: 1024 × 1024 × 112–153 slices).

---

## 3. Line selection

**Source list:** `data_download_methods/elife-98405-fig1-data1-v2.xlsx - Cell type lines.csv`
(eLife 98405, Figure 1 data 1: 4433 rows, 3060 Adult). "CSV row" below is the 0-based index among
the Adult rows.

**Design:** a 2 × 2 of fly sex × imaged area (f/m × brain/vnc), 5 lines per cell, one image per line.
A cell is about the **image** (sex of the fly, brain or VNC stack), not the line's expression
pattern.

**Rules:**
1. Adult lines in CSV order. The 2026-11-16 picks were recorded as "CSV order, rarest cell first".
   That date's 63x picks for f_vnc / m_brain / m_vnc are kept unchanged.
2. MCFO only: effector `hsPESTOPT_attP3_3stop1_X_0036`, merged sample records (not 63x LSM tiles).
3. One fly per line, pinned by `slide_code`. The fly must have a **3-colour (`sssr`)** MCFO image
   at **both 20x and 63x** for the cell's sex and area. So 20x and 63x are the same specimen.
4. If a line has several such flies, take the first by (release, slide_code, image id).

**f_brain swap (2026-11-17):** the original f_brain lines SS00043, SS00078, SS00090, SS00098 and
SS00191 (rows 0–4) were dropped. Their 20x images are 2013 screen scans with **1 signal channel +
reference** (h5j `channel_spec = sr`; blank `channel_spec` in the S3 metadata). Four of them have no
3-colour 20x image at all; SS00090 has some, but only from other flies. The replacements are the
next 5 Adult lines in CSV order that satisfy rule 3:
- **Skipped:** rows 5, 7, 8, 9 (only 63x is 3-colour), rows 12–14 and 16–20 (no merged MCFO
  sample), row 21 (no same-fly 63x).
- **Not chosen:** the next qualifying line, SS47405 (row 23, slide `20200918_20_D2`, 0.52 µm). It
  is the swap to make if a uniform 0.52 µm XY is wanted instead of SS47398's 0.59 µm.

**Note on m_brain:** all five m_brain lines are annotated "VNC only" in the CSV. Their brain stacks
may hold few labelled neurons.

| Cell | Line | CSV row | Expression (CSV) | Cell types (CSV) | slide_code | 20x image id | Release | Voxel (µm) | Zarr shape (C,Z,Y,X) |
|---|---|---|---|---|---|---|---|---|---|
| f_brain | SS02195 | 6 | both | PEcG | 20160603_20_E3 | 8684845 | Wolff et al 2024 | 0.52×0.52×1 | 3,115,1024,1024 |
| f_brain | SS02718 | 10 | brain only | vDeltaA_a, vDeltaA_b | 20151223_23_D3 | 8686697 | Wolff et al 2024 | 0.52×0.52×1 | 3,137,1023,1023 |
| f_brain | SS04778 | 11 | both | IbSpsP | 20160120_21_G1 | 8687640 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,121,1024,1024 |
| f_brain | SS27853 | 15 | both | PEG | 20160715_21_C2 | 8684731 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,128,1024,1024 |
| f_brain | SS47398 | 22 | both | LNO1 | 20200918_20_A5 | 8699011 | Split-GAL4 Omnibus Broad | **0.59×0.59×1** | 3,123,1024,1024 |
| f_vnc | SS31997 | 282 | VNC only | Power muscle motor neuron population | 20170217_20_A1 | 8547283 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,112,1024,1024 |
| f_vnc | SS34781 | 289 | VNC only | i2 MN | 20170331_23_A1 | 8545263 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,123,1024,1024 |
| f_vnc | SS42475 | 328 | VNC only | XBI002 0A, C2BI005 7B | 20190426_27_B2 | 8544976 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,135,1024,1024 |
| f_vnc | SS49779 | 391 | VNC only | WBL022 3B, WUI005 3B, WBI015 3B, WBI016 03B | 20191018_20_H4 | 8544617 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,133,1023,1024 |
| f_vnc | SS53435 | 414 | VNC only | bilateral local interneuron, leg bilateral interneuron | 20190329_20_E1 | 8543354 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,132,1024,1024 |
| m_brain | SS51895 | 188 | VNC only | LUI22, LUL174 | 20190517_22_E2 | 8603196 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,145,1024,1024 |
| m_brain | SS57939 | 194 | VNC only | LUI22 | 20190524_24_A4 | 8607749 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,131,1024,1024 |
| m_brain | SS31259 | 273 | VNC only | WBL030 3B, WBI018 11B, WBI019 11B | 20170616_24_C2 | 8546128 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,112,1024,1024 |
| m_brain | SS37231 | 293 | VNC only | hi1 MN, hi2 MN | 20170420_20_A3 | 8546027 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,125,1024,1024 |
| m_brain | SS37233 | 294 | VNC only | WBL034 19B, WBL035 19B, WBL038 19B | 20170420_19_A6 | 8545967 | Dorsal VNC 2023 | 0.52×0.52×1 | 3,135,1024,1024 |
| m_vnc | SS33343 | 155 | VNC only | LUL92, LUL93, LUL97, LUL100 | 20190215_24_D1 | 8597465 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,143,1024,1024 |
| m_vnc | SS44255 | 164 | VNC only | LUL50, LUL145 | 20190419_22_D1 | 8605012 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,152,1024,1024 |
| m_vnc | SS46225 | 165 | VNC only | LBI64 | 20190404_25_A1 | 8606652 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,125,1024,1024 |
| m_vnc | SS46730 | 173 | VNC only | LUI12, LUL24 | 20180914_19_B3 | 8591606 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,134,1024,1024 |
| m_vnc | SS47847 | 174 | VNC only | LUL89 | 20190405_23_E1 | 8611784 | Split-GAL4 Omnibus Broad | 0.52×0.52×1 | 3,153,1024,1024 |

The 20 h5j stacks total 486.6 MB.

---

## 4. Build

Every set is built with **`flylight-mcfo`** (submodule `flylight-mcfo/`, a pip-installable package; the
full config reference is [`flylight-mcfo/README.md`](../../flylight-mcfo/README.md)). It replaced
`download_mcfo.py`, `prepare_himanshu_for_ppp.py`, `resample_himanshu_zarr.py` and their sbatch scripts on
2026-12-01 (they are in git history).

One YAML config per set, in `data_download_methods/configs/`: `himanshu_20x.yaml`, `himanshu_20x_2k.yaml`,
`mcfo20x_vnc_1k.yaml`, `mcfo20x_brain_1k.yaml`, plus `hg_hits_20x.yaml` (the HG hits list, an example).
This set's line list is [`data_download_methods/himanshu_lines.tsv`](../../data_download_methods/himanshu_lines.tsv)
(columns `ss sex area slide_code`; a blank column means any). A run has three stages, and each writes a
receipt `data_download_methods/receipts/<stage>/<name>_<timestamp>.{tsv,yaml}` (the YAML holds the full
config, the counts and the tool version):

| Stage | What it does | Receipt (`<stage>/`) |
|---|---|---|
| `select` | Lists the 54 releases, copies the metadata of every release folder that holds a candidate line to `downloads/<release>/<SS>/`, and picks per rules 2–4 | `choosing/`: one row per line: status, reason, image, S3 key, bytes |
| `download` | Fetches the picked stacks to `downloads/<release>/<SS>/`; files already there with the same size are kept | `downloaded/`: line, file count, bytes, local path |
| `convert` | Decodes each h5j (PyAV), drops the reference channel and writes the zarr (§2) | `converted/`: volume, shape, voxel size, files, bytes, status |

It runs in `env/mcfo.ext3` (conda env `mcfo`, built by `sbatch/env/mcfo_env_create_sbatch.sh`) through
`sbatch/data/flylight_mcfo_sbatch.sh` (CPU partition `cs`, 8 CPU, 64 GB):

```bash
C=data_download_methods/configs/himanshu_20x.yaml
CONFIG=$C STAGE=select   sbatch sbatch/data/flylight_mcfo_sbatch.sh    # picks only (choosing receipt)
CONFIG=$C STAGE=download sbatch sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=$C STAGE=convert  sbatch sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=$C STAGE=all SET="select.max_lines=1 convert.out=/tmp/x" sbatch ...   # smoke test: one line end to end
CONFIG=$C STAGE=select SET="select.offline=true" sbatch ...                   # re-select from the cached metadata
```

Settings the old scripts did not have:
- `select.source`: `elife`, `hg_hits`, `s3_all` or `file`.
- `select.alignment`: `unaligned`, `gendered` or `unisex`.
- `convert.format`: `zarr`, `tiff` or `nifti`.
- `convert.bits`: 8, 12 or 16.
- `convert.normalize`: `clip`, `percentile` or `minmax`.
- `convert.voxel_size_um`: resampling, e.g. 0.44 for the FISBe grid.

`select.require_voxel_size` (on by default) skips images whose metadata has no voxel size. §7 had to fix that by hand.

**Runtime with the old scripts (2026-11-17, job 23536277, 23 min):** about 7 min for the S3 metadata scan +
download, then about 45–60 s per volume to convert, one at a time (`convert.workers` runs several at once).

**Checks of `flylight-mcfo` against the old builds (2026-12-01, test jobs 25333564 / 25334022):**
- **Selection**, offline from the cached metadata:
  - `himanshu_20x.yaml` gives the same 20 images as `downloads/mcfo_manifest_20x.tsv`.
  - `himanshu_20x_2k.yaml` gives the same 2000 lines and images as `downloads/mcfo_manifest_20x_2k.tsv`, except one line. SS22315 is selected with image 8639854 (Nern et al 2024, slide `20160909_20_D1`, has a voxel size), so SS03805 drops to `over_limit`. The hand edit had dropped the whole line SS22315, because its first image (8639856, Nern et al 2023) has no voxel size.
  - The other three lines without a voxel size (SS02943, MB583B, SS04924) come out as `no_voxel_size`, as in the hand edit.
  - Brain / VNC is 1268 / 732, as built.
- **Convert**: `volumes/raw`, `volumes/raw_normalized` and `voxel_size_um` are bit-identical to the built zarrs for:
  - 2 `himanshu_20x` volumes (12-bit);
  - 2 `himanshu_20x_2k` volumes (8-bit, chunks (1, ≤128, 512, 512));
  - SS31997 at 63x resampled to 0.44 µm, against `himanshu_r044` (including `effective_voxel_size_um`).
- **End to end** (online scan, metadata, download): per-channel TIFF + JSON spacing, the ImageJ hyperstack and NIfTI all hold the same voxels as the 12-bit zarr; the percentile normalization matches numpy's `inverted_cdf` percentiles.
- **`hg_hits_20x.yaml`** (offline): of the 295 lines, 214 have a 3-colour 20x image (107 brain / 107 VNC, 59 f / 155 m), 79 have no merged MCFO sample and 2 have no 3-colour 20x image.

**Checks done at the 2026-11-17 rewrite** (replaced `s3_download_fast.sh` and its sbatch jobs):
- `download_mcfo.py --objective 63x` reproduced the old 63x manifest exactly (20/20 rows, all
  columns), both with and without slide codes pinned.
- The new converter gave bit-identical `raw` / `raw_normalized` to the old one on a 63x volume
  (SS00191).

---

## 5. Inference settings

- **Command:** [`ppp_new_dataset_inference.md`](../ppp/ppp_new_dataset_inference.md) ("Preferred: split
  pipeline without evaluate"): `--datasets himanshu_20x --config datasets_test_himanshu_20x.toml
  --stage all --no-eval`, in a new exp dir (e.g. `himanshu20x-e1.3` with EXP 1.3 @ 23000 copied in).
- **No rm1500 (decision 2026-11-17):** Himanshu inference keeps the raw `vote_instances`. Do not
  run `filter_small_instances.py` and do not use `eval_rm*.toml`. The only size filter is PPP's
  label-stage `[vote_instances] ignore_small_comps = 200` (`original_default.toml`, all datasets).
  It drops foreground components under 200 voxels from the mask before patch voting.
- **Scale:** checkpoints are trained on FISBe at 0.44 µm isotropic. Native 20x is about 1.2×
  coarser in XY and about 2.3× coarser in Z, and SS47398 is 0.59 µm in XY. Volumes are fed at the
  native grid; resampling (`convert.voxel_size_um: 0.44` in a flylight-mcfo config) is optional.
- **Size:** about 2.7 Gvox per channel over 20 volumes (2614 slices of 1024²), similar to `himanshu_r044`.
- **Cleanup:** strip `pred_affs` by hand afterwards (`strip_pred_affs.py --arrays volumes/pred_affs`).
  Auto-strip only runs after evaluate.

---

## 6. FlyLight S3 metadata notes

- A line sits in 3–4 releases (e.g. Split-GAL4 Omnibus Broad, Wolff et al 2024, Dorsal VNC 2023);
  scan all of them.
- Some Omnibus Broad folders hold metadata only, with no stacks (e.g. SS58626).
- Releases with `<SS>.metadata.json` list all images. Others have only per-image
  `*-metadata.json`, which lacks `imaging_project`, `id` and `voxel_size`. There, MCFO is detected
  from the effector and the id is parsed from the file name.
- A 63x MCFO sample is one merged record (has the h5j stack keys) plus 2 tile records (only
  `-imageN.lsm.bz2`).
- `channel_spec`: `sssr` = 3 MCFO colours + reference. A blank value on the 2013 20x screen images
  means `sr` in the h5j (1 signal channel).
- 20x voxel sizes: 0.46 × 0.46 × 1.0 (2013), 0.52 × 0.52 × 1.0 (most), 0.59 × 0.59 × 1.0 (some 2020).
  63x: 0.19 × 0.19 × 0.38.
- `unisex` aligned stacks are `JRC2018_Unisex_20x_HR` (a template space, not a fly sex).

---

## 7. 2k set (`himanshu_20x_2k`)

A large no-GT set for inference at scale, decided 2026-11-20 (first asked as 1000, then 5000, then
settled on 2000 because one fly per line is all the CSV allows).

**Selection:** the first 2000 Adult lines of the eLife CSV (CSV order) that have a 3-colour (`sssr`)
20x merged MCFO image whose unaligned stack is on S3. One image per line. The 63x same-fly rule of §3 is
dropped and sex is not filtered. **Area is balanced** (`--balance-area`, user choice 2026-11-22): each line
takes its first image (by release, slide_code, image id) from whichever of brain / VNC has fewer
selected lines so far (ties: brain), or from the other area if it has no match there.
Without balancing, the first image is nearly always the brain one: the first dry run (job 23895376,
kept as `downloads/mcfo_manifest_20x_2k_brainfirst.tsv`) picked 1996 brain / 4 VNC. Only about 42% of
qualifying lines have a 3-colour 20x VNC image, so the balanced set cannot reach 1000 / 1000.
The balanced re-selection (job 24093693) gave **1268 brain / 732 VNC** (f brain 1139, m VNC 512,
f VNC 221, m brain 128 before the swap below).
The pool is 2019 qualifying lines (956 no MCFO, 85 no 3-colour 20x), so nearly the whole CSV is used.
**No voxel size → replaced:** 4 picks (SS02943, SS22315, MB583B, SS04924) are merged images with a blank
`voxel_size` in the metadata and the h5j, and the converter refuses them. For SS02943 the two source LSMs were
imaged at different zooms (0.46 and 0.52 µm), so the merged grid is unknown. They were marked
`no_voxel_size` in the manifest and the next 4 qualifying lines (SS03175, SS03640, SS03730, SS03805, all
brain) were promoted from `over_limit`. The unedited manifest is `downloads/mcfo_manifest_20x_2k_orig.tsv`.
`flylight-mcfo` makes this skip itself (`select.require_voxel_size`, status `no_voxel_size`).
The first 2000 lines include the 20 lines of §3, possibly a different fly (slide code not pinned).

**Arrays:** `volumes/raw` is uint8 `min(raw >> 4, 255)`: the 12-bit range kept, 16-count steps,
and most background (raw < 16) becomes 0. `raw_normalized` is float16 as in §2, which is what PPP reads.
Chunks are (1, 128, 128, 128) to keep the file count down: 773 files for a volume with Z > 128 (2 Z-chunks × 8 × 8 × 3
channels × 2 arrays + metadata), 389 for Z ≤ 128, vs about 5,000 at 64³. On 2026-11-29 the set was rechunked
in place to (1, ≤128, 512, 512) (`data_download_methods/rechunk_zarr.py`, job 25099768, values verified):
1,227,280 → 90,080 files (55 per volume with Z > 128, 31 for Z ≤ 128). `himanshu_20x_2k.yaml` writes that layout directly.

**Files:** `data_download_methods/himanshu_2k_candidates.tsv` (all 3060 Adult lines, `ss` only),
`himanshu_2k_lines.tsv` (the 2000 picks pinned with sex/area/slide_code, for the record),
`downloads/mcfo_manifest_20x_2k.tsv` (picks + `over_limit` rows = the rest of the qualifying pool).

**Build** (config `data_download_methods/configs/himanshu_20x_2k.yaml`):
```bash
C=data_download_methods/configs/himanshu_20x_2k.yaml
# 1. online scan of all 3060 Adult lines (7062 release folders, ~5 h in 2026-11) -> choosing receipt
CONFIG=$C STAGE=select sbatch --cpus-per-task=16 --mem=32g sbatch/data/flylight_mcfo_sbatch.sh
# 1b. re-select from the cached metadata (lists only the candidate folders on S3; minutes)
CONFIG=$C STAGE=select SET="select.offline=true" sbatch --cpus-per-task=16 --mem=32g sbatch/data/flylight_mcfo_sbatch.sh
# 2. download the picks of the newest choosing receipt; 3. convert. Both resume: finished files are kept,
#    an interrupted zarr is left as *.zarr.partial and rebuilt.
CONFIG=$C STAGE=download sbatch sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=$C STAGE=convert  sbatch --cpus-per-task=16 --mem=96g sbatch/data/flylight_mcfo_sbatch.sh
```

**Built** 2026-11-22 (job 24103438, 8 h 06 min: ~5 h downloading at 4 streams, then converting): 2000 ok,
**688 GB, 1,227,281 files** (344 MB per volume, above the estimate below), h5j 60.6 GB in `downloads/`.

**Size estimate** (from the 20 `himanshu_20x` volumes, mean 3 × 131 × 1024²): float16 ≈ 250 MB +
uint8 ≈ 28 MB ≈ 280 MB per volume → ≈ 560 GB for 2000 (450–650 GB), plus ≈ 71 GB of h5j in `downloads/`.
Uncompressed it would be ≈ 2.5 TB. Data config: `configs/data/datasets_test_himanshu_20x_2k.toml`.

---

## 8. Non-CSV brain / VNC sets (`mcfo20x_vnc_1k`, `mcfo20x_brain_1k`)

Requested 2026-11-22: 1000 brain ("head") and 1000 VNC samples from split lines **outside** the Himanshu
list, with the same settings as the 2k set (FlyLight areas are only `Brain` and `VNC`; "head" = Brain).

**Lines:** `data_download_methods/mcfo_noncsv_candidates.tsv`: the 9843 SS line folders on S3 (54
releases, 10,810 folders, mostly Split-GAL4 Omnibus Broad) that are in **no** row of the eLife CSV
(adult or larval). They are in a fixed random order (`random.Random(0).shuffle` of the sorted names), so
picks spread across releases and years instead of favouring old low-numbered lines.

**Selection:** same rules as §7 (20x, 3-colour `sssr`, merged MCFO, unaligned stack on S3, first image
by release/slide_code/id, one image per line; picks with a blank `voxel_size` are dropped and replaced by the
next `over_limit` line, as in §7). **Disjoint lines:** the VNC set is picked first (VNC
images are scarcer), the brain set from the candidates minus the 1000 VNC lines.

**Arrays:** as §7 (uint8 `raw >> 4` + float16 `raw_normalized`), but chunks **(1, 128, 256, 256)**
(197 files for a volume with Z > 128, 101 for Z ≤ 128; tested 2026-11-22 on SS00090: 212 MB vs 207 MB at 128³)
to save file quota; the 2k set keeps 128³.

**Build** (configs `data_download_methods/configs/mcfo20x_{vnc,brain}_1k.yaml`). The brain config drops the VNC
set's lines with `select.exclude: [downloads/mcfo_manifest_20x_vnc_1k.tsv]` (the 2026-11-22 picks); after a fresh
VNC selection, point it at that run's choosing receipt instead.
```bash
for N in mcfo20x_vnc_1k mcfo20x_brain_1k; do
  CONFIG=data_download_methods/configs/$N.yaml STAGE=all \
    sbatch --cpus-per-task=16 --mem=96g sbatch/data/flylight_mcfo_sbatch.sh
done
```

**Selection results (2026-11-23):**

| | VNC (`mcfo20x_vnc_1k`) | Brain (`mcfo20x_brain_1k`) |
|---|---|---|
| Job | online scan 24095385 (8 h 54 min) | offline 24166967 (1 h 45 min) |
| Lines scanned | 9843 | 8843 (candidates minus VNC picks) |
| Qualifying (picked + `over_limit`) | 1559 | 4168 |
| Blank `voxel_size` replaced | 3 (SS01159, SS24825, SS22377) | 21 |
| Sex | 797 m / 203 f | 973 f / 27 m |
| Release | 973 Omnibus Broad | 912 Omnibus Broad, 34 SEZ 2021, 21 Aso 2021 |
| Z (slices) | 89–162, 335 with Z ≤ 128 | 96–164, 491 with Z ≤ 128 |
| h5j | 21.0 GB | 32.5 GB |
| Build job | 24166968 (2 h 20 min) | 24174193 (1 h 10 min) |
| Built | 1000 ok, **265 GB, 164,841 files** | 1000 ok, **352 GB, 149,673 files** |

The two sets share no line, and neither shares a line with the eLife CSV (checked). The unedited
manifests are kept as `downloads/mcfo_manifest_20x_{vnc,brain}_1k_orig.tsv`.

Built 2026-11-23; `ppp_datasets.py --count` gives 1000 for each. Scratch afterwards: 2.03 TB / 4.07M files (81% of the
file quota). Data configs: `configs/data/datasets_test_mcfo20x_{vnc,brain}_1k.toml`.

---

## 9. History

| Date | Change |
|---|---|
| 2026-11-16 | Switched from parent Gen1 MCFO lines to the split lines' own MCFO. 2 × 2 design, 63x, 20 lines (`filelist.txt`, `s3_download_fast.sh --mode mcfo`). |
| 2026-11-17 | 63x resampled to 0.44 µm (`himanshu_r044`). Inference with EXP 1.3 @ 23000 + rm1500 filter → `metrics/ppp/himanshu-e1.3-rm1500`. |
| 2026-11-17 | Pipeline simplified: `himanshu_lines.tsv`, `download_mcfo.py`, `himanshu_sbatch.sh`. Default switched to 20x at the native grid (`himanshu_20x`). |
| 2026-11-17 | f_brain cell swapped to 3-colour lines (§3). `--min-signal-channels 3` added. rm1500 dropped for Himanshu inference. |
| 2026-11-20 | 2k set (§7): `download_mcfo.py --max-selected`, line-level metadata fetch only; `prepare_himanshu_for_ppp.py --raw-u8-shift --chunk --workers`, atomic `.partial` writes. |
| 2026-11-22 | Non-CSV sets `mcfo20x_vnc_1k` / `mcfo20x_brain_1k` (§8): `mcfo_noncsv_candidates.tsv`, sbatch `AREA`, `--chunk Z,Y,X`. |
| 2026-11-22 | 2k set area-balanced: `download_mcfo.py --balance-area --offline --from-manifest --limit`; brain-first manifest kept as `_brainfirst`. |
| 2026-11-22/23 | 2k set built (688 GB). Picks without `voxel_size` replaced in all three manifests. VNC (265 GB) and brain (352 GB) sets built. |
| 2026-11-29 | 2k set rechunked in place to (1, ≤128, 512, 512) (`rechunk_zarr.py`, job 25099768): 1.23M → 90k files. |
| 2026-12-01 | Pipeline replaced by the `flylight-mcfo` package (submodule `flylight-mcfo/`, env `env/mcfo.ext3`): YAML configs in `data_download_methods/configs/`, receipts in `data_download_methods/receipts/`; sources elife / hg_hits / s3_all / file, alignment, formats zarr / tiff / nifti, bits 8 / 12 / 16, normalization clip / percentile / minmax, resampling. Old scripts removed. `cell_split/` moved to `data_download_methods/cell_split/`. |
