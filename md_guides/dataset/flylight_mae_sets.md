# FlyLight MCFO sets for MAE pretraining (clean slate, 2026-12-04)

Last updated 2026-12-04.

Four no-GT MCFO sets from the public FlyLight bucket (`s3://janelia-flylight-imagery`), built with
`flylight-mcfo` for the restarted nnssl MAE experiments. They replace every earlier FlyLight set
(`himanshu*`, `mcfo20x_{brain,vnc}_1k`, record in [`himanshu.md`](himanshu.md)), which was deleted the same day
together with all of `datasets/derived/` and the old h5j downloads.

## 1. Sets

| # | Name | N | Lines | Objective | Voxel size | Config |
|---|---|---|---|---|---|---|
| 1 | `mcfo20x_elife_2k` | 2000 | eLife 98405 Adult rows | 20x | native | `data_download_methods/configs/mcfo20x_elife_2k.yaml` |
| 2 | `mcfo40x_5k` | 5000 | not in the eLife table, `^(VT\|R)\d` | 40x | 0.44 iso (native) | `mcfo40x_5k.yaml` |
| 3 | `mcfo20x_5k` | 5000 | not in the eLife table, `^(SS\|MB\|SL\|LH\|OL\|VT\|R)\d` | 20x | native | `mcfo20x_5k.yaml` |
| 4 | `mcfo20x_r044_5k` | 5000 | same pool as #3 | 20x | resampled to 0.44 iso | `mcfo20x_r044_5k.yaml` |

All four are `datasets/flylight/<name>/test/<stem>.zarr`. Each holds `volumes/raw` uint8 = `min(raw >> 4, 255)`
(C, Z, Y, X) with 3 channels and chunks (128, 512, 512). There is **no** `raw_normalized`; nnssl normalizes itself.
Root attrs: `voxel_size_um` [x, y, z], line, image id, release, slide code, area, sex, source key, and for #4
the source voxel size and shape.

## 2. Selection rules (user decisions 2026-12-04)

- **Unique images across all four sets.** Lines may repeat; outside eLife there are only 4,575 lines with 40x
  MCFO and about 7,600 with 20x MCFO. Each set's `select.exclude_images` lists the earlier sets, and the sets were
  selected in table order.
- **Non-eLife** means the line is in no row of the eLife table (`exclude: [elife_all]`, Adult and larval rows).
- **One 40x set only.** 40x MCFO exists only in the `Gen1 MCFO` release (Gen1 GAL4 lines R*/VT*). Its stacks are
  already 0.44 µm isotropic, so "40x resampled to 0.44" and "40x native" would be the same data.
  `voxel_size_um: 0.44` resamples only outliers. The 40x brain stack is the central-brain tile (about 688 × 688 × 400,
  no optic lobes); the VNC stack is about 920 × 925 × 340.
- **20x pool = all non-eLife lines**: split lines (SS/MB/SL/LH/OL) plus Gen1 GAL4 lines (release
  `Annotator Gen1 MCFO`, mostly brain). The 35,933 `IS*` lines in Omnibus Broad are skipped: they are 1-colour
  Chrimson-Venus images, not MCFO.
- Brain/VNC **50/50** per set (`balance_area`); if one area ran short, the other would fill the rest.
- **Round-robin** (`max_images`, `per_line: null`): lines are shuffled with seed 0, every line gives one image
  before any line gives a second, and a line's images are taken in a seeded random order (`image_order: random`).
- Every image is 3-colour (`sssr`), has its unaligned stack on S3, and has a voxel size in its metadata.
- #3 and #4 share pool, seed and line order. #4 excludes #3's images, so it takes the next image of the same lines:
  the two sets are **matched by line and area, with different flies**. #4 must be selected online (offline sees
  only cached lines; a different list shuffles differently).

## 3. Build

```bash
A=--account=torch_pr_61_tandon_priority
CONFIG=data_download_methods/configs/<name>.yaml STAGE=select   sbatch $A sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=... STAGE=download sbatch $A sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=... STAGE=convert  sbatch $A --cpus-per-task=16 --mem=128g sbatch/data/flylight_mcfo_sbatch.sh
```

Receipts: `data_download_methods/receipts/{choosing,downloaded,converted}/<name>_<time>.{tsv,yaml}`.

## 4. Results

(filled in after the build)
