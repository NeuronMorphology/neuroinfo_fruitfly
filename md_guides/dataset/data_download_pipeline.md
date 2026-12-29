# How the `data_download_methods/` pipeline works

Last updated 2026-12-17.

This guide follows a FlyLight MCFO dataset from the public Janelia bucket (`s3://janelia-flylight-imagery`) to
`datasets/flylight/<name>/test/*.zarr`. It explains each stage: what it does, what it writes, and how it resumes.
It also covers how to run the pipeline on Greene and what the other files in `data_download_methods/` are for.

Two other pages go with this one:
- [`flylight-mcfo/README.md`](../../flylight-mcfo/README.md) lists every config key with its default.
- [`flylight_mae_sets.md`](flylight_mae_sets.md) records the sets built so far.

---

## 1. Overview

The code is the **`flylight-mcfo`** package. It lives in the submodule `flylight-mcfo/` (`NeuronMorphology/flylight-mcfo`)
and is installed editable in `env/mcfo.ext3`. `data_download_methods/` holds the inputs: one YAML config per
dataset, and line lists. It also holds the record of each build: the receipts. A dataset is built by running its
config through three stages:

```
data_download_methods/configs/<name>.yaml
      │
      ▼
 select     S3 metadata only: index the releases, read each candidate line's image records, pick images
      │       → receipts/choosing/<name>_<time>.{tsv,yaml}         (metadata JSON cached in downloads/)
      ▼
 download   fetch the picked .h5j stacks; no S3 scan (keys and sizes come from the choosing receipt)
      │       → downloads/<release>/<line>/<stack>.h5j
      │       → receipts/downloaded/<name>_<time>.{tsv,yaml}
      ▼
 convert    decode h5j → drop reference channel → (resample) → bit depth (+ normalize) → write
              → <convert.out>/<stem>.zarr + manifest.csv            (datasets/flylight/<name>/test)
              → receipts/converted/<name>_<time>.{tsv,yaml}
```

Each stage is a separate command, so each one can run as its own SLURM job. `download` and `convert` both read the
**choosing receipt**, which is the newest one for the run's `name`. Neither reads the other's output. So the
choosing receipt alone defines which images are in a dataset. Every stage can be rerun after an interruption and
continues where it stopped (§6, §7).

A **version config** (`source: <set name>`, flylight-mcfo 0.3.0) skips `select` and reads the choosing receipt of
another set, so several datasets (other bits, normalization, voxel size or format) are built from one set's h5j
without copying its `select` block (§4).

## 2. What is in `data_download_methods/`

| Path | What it is | Used by |
|---|---|---|
| `configs/*.yaml` | One run config per dataset. **Current** (MAE sets, 2026-12-04): `mcfo20x_elife_2k`, `mcfo40x_5k`, `mcfo20x_5k`, `mcfo20x_r044_5k`. **Record only**, data deleted 2026-12-04: `himanshu_20x`, `himanshu_20x_2k`, `mcfo20x_brain_1k`, `mcfo20x_vnc_1k`. **Example**: `hg_hits_20x`. **Version configs** (`source:`): `mcfo40x_z8_5k` (of `mcfo40x_5k`) | `flylight-mcfo` |
| `receipts/{choosing,downloaded,converted}/` | One TSV + YAML per stage run (§8). The columns are listed in [`receipts/README.md`](../../data_download_methods/receipts/README.md) | written by every stage; read by `download`, `convert` and `exclude_images` |
| `cell_split/elife-98405-fig1-data1-v2.xlsx - Cell type lines.csv` | eLife 98405 Fig. 1 data 1: the split-line cell-type table (3060 Adult lines). The package ships its own copy, which `source: elife` reads unless `sources.elife` names another path | `ipynb/eda/flylight-eda.ipynb`, `split_eda.ipynb` |
| `cell_split/Split omnibus screen_HG - hits_concat_df.csv` | The HG hits list (295 lines, column `line`) | `source: hg_hits` (`hg_hits_20x.yaml`) |
| `himanshu_lines.tsv`, `himanshu_2k_lines.tsv`, `himanshu_2k_candidates.tsv`, `mcfo_noncsv_candidates.tsv` | Pinned line lists of the deleted sets. One line per row, columns `ss sex area slide_code`; `#` starts a comment | `source: file` and `exclude` in the record-only configs |
| `fisbe.sh` | sbatch job that downloads FISBe v1.0 (Zenodo 10875063) into `datasets/fisbe/` and unzips it. Not part of `flylight-mcfo` | `sbatch data_download_methods/fisbe.sh` |
| `rechunk_zarr.py` | Rewrites zarr arrays in place with larger chunks, to cut the file count (quota). Lossless and resumable | `sbatch/data/rechunk_zarr_sbatch.sh` |
| `currate_dataset.ipynb` | The first notebook that picked Himanshu lines from the eLife table. Legacy | — |

## 3. Code map (`flylight-mcfo/src/flylight_mcfo/`)

| Module | Role |
|---|---|
| `cli.py` | The command line: `flylight-mcfo {select,download,convert,all,show} <config> [--set k=v ...] [--receipt <tsv>]` |
| `config.py` | `DEFAULTS`; `load` merges the config over them, applies `--set` and runs `validate`; `normalization`; `target_voxel_size` |
| `sources.py` | Candidate line lists (`wanted_lines`), `exclude` entries, and the image ids for `exclude_images` |
| `s3.py` | One anonymous boto3 client per thread. `list_dir` lists a folder; `fetch` downloads a file with a size check and a `.partial` name |
| `select.py` | Stage 1 (§5) |
| `download.py` | Stage 2 (§6) |
| `h5j.py` | `read_h5j` decodes a stack (HDF5 + H.265 through PyAV); `stem_from_h5j`; `force_three_channels` |
| `convert.py` | Stage 3 (§7): `process_one`, `resample`, `normalize`, `to_bits` |
| `writers.py` | Zarr, TIFF and NIfTI writers. Each writes under a `.partial` name and renames when complete |
| `receipts.py` | `new_stem`, `latest`, TSV/YAML I/O, and `tool_info` (package version + git commit) |

The package's own tests are in `flylight-mcfo/tests/` (config and sources, selection, writers). Run them with
`pytest` inside `env/mcfo.ext3`.

## 4. Config

- **Only what differs.** A config holds only the keys that differ from the defaults. `config.load` works in three
  steps:
  1. It merges the config over `DEFAULTS`. An unknown key is an error, so typos fail at once.
  2. It applies each `--set key.sub=value`. The value is parsed as YAML: `--set select.max_lines=10` gives an int,
     and `--set convert.normalize=null` turns normalization off.
  3. It validates the result. For example, `max_lines` and `max_images` cannot both be set, and
     `per_line: null` is allowed only with `max_images`.
- **Relative paths** (`receipts_dir`, `download.dir`, `convert.out`, `lines_file`, `exclude` files) resolve against
  the current directory. Every config here is written for the **repo root**, and the sbatch wrapper `cd`s there.
- **`name`** names the receipts. `download`, `convert` and `exclude_images` find receipts by name, so every dataset
  needs its own `name`; use the dataset name.
- **Set and version configs.** A *set config* has a `select` block and picks the images. A *version config* sets
  `source: <set name>` instead, has no `select` block, and holds only `name`, `source`, `receipts_dir`,
  `download.dir` and its `convert` block:
  - `download` and `convert` use the newest choosing receipt of `source` (or `--receipt`);
  - its receipts are named after its own `name`, so it is still one dataset with its own receipts;
  - `select` refuses a version config, and `STAGE=all` runs `download` + `convert`;
  - each version decodes the h5j again; nothing is stored in between, and the output is exactly what a set config
    with the same `convert` block writes. Keep the h5j in `downloads/` while new versions may be wanted.

  The top-level `source` (a run name) is not `select.source` (where the line list comes from).
- **Shared folders.** All configs here set `receipts_dir: data_download_methods/receipts` and
  `download.dir: downloads`. So every set shares one metadata and h5j cache in `downloads/` (gitignored).
- **Checking a config.** `flylight-mcfo show <config>` prints the resolved config with every default filled in.
  Every receipt YAML stores the same thing under `config:`.

## 5. Stage 1: `select`

`select.run` goes through these steps in order:

1. **Bucket index.** It lists every release folder at the bucket root (about 54 in 2026-11) and the line folders in
   each (`s3_index`). With `select.offline: true` it uses `cached_index` instead, which sees only the release/line
   folders whose metadata an earlier run left in `download.dir`.
2. **Candidate lines** (`sources.wanted_lines`):
   1. Take the lines of `select.source` (table below).
   2. Drop the lines of every `select.exclude` entry. An entry can be a source name, a line-list file or a
      choosing receipt.
   3. Keep only names that match `line_pattern`.
   4. With `order: random`, sort the names, then shuffle them with `seed`.
   5. Lines with no sex or area of their own get `select.sex` and `select.area`. Only a `file` list can give a line
      its own.

   | `source` | Lines |
   |---|---|
   | `elife` | Adult rows of the eLife 98405 table, in table order |
   | `elife_all` | Every row of that table, Adult and larval (mostly used inside `exclude`) |
   | `hg_hits` | The `line` column of the CSV at `sources.hg_hits` |
   | `s3_all` | Every line folder on the bucket, from the index |
   | `file` | `select.lines_file`, one line per row: `ss [sex [area [slide_code]]]` |

3. **Scan** (`scan_folder`, `parallel` threads). A line sits in 3–4 releases, and the stage scans every
   (release, line) folder that holds a candidate:
   1. It lists the folder.
   2. It copies the folder's metadata to `download.dir/<release>/<line>/`: just `<line>.metadata.json` if the
      release has one, otherwise every per-image `*-metadata.json`.
   3. It turns the JSON into image records and keeps the **merged MCFO** records: those with
      `imaging_project: MCFO` that carry stack keys. Per-image JSON has no project field, so there MCFO is
      detected from an `hsPESTOPT`/`MCFO` effector. 63x tile records have no stack keys and are dropped.
   4. It fills in a record's `s3_key` only if the folder listing holds the stack for `alignment`:
      `unaligned_stack`, `aligned_jrc2018_gender_stack` or `aligned_jrc2018_unisex_hr_stack`.

   A folder that fails to list is logged and noted in the line's `reason`, and the run goes on.
4. **`exclude_images`.** Each entry is a choosing receipt path, or a run name, which means that run's newest
   choosing receipt. Every image id those receipts selected is removed from the records before picking.
5. **Matches per line** (`pick`). A record matches if all of these hold:
   - its objective, sex, area and slide code (if one is given) match;
   - `channel_spec` has at least `min_signal_channels` × `s` (`sssr` = 3 colours + reference);
   - it has a voxel size (when `require_voxel_size` is set);
   - its stack is on S3.

   Matches are sorted by (release, slide code, image id). Copies of one image id from other releases are dropped.
   With `image_order: random`, the matches are then shuffled with the per-line seed `<seed>:<line>`, so a line's
   order does not depend on which other lines are in the run.
6. **Choosing images**, in one of two modes:
   - **Per-line mode** (`max_lines`, the default; `choose`). The stage walks the lines in order and takes the first
     `per_line` matches of each. With `area: any` and `balance_area: true`, a line gives its images from the area
     (brain or VNC) with fewer selected lines so far, brain on ties. If the line has nothing in that area, it gives
     them from the other. Lines after the first `max_lines` lines with a pick become `over_limit`.
   - **Round-robin mode** (`max_images`; `choose_round_robin` → `round_robin`). The stage picks exactly
     `max_images` images, in passes over the line order: pass 1 takes one image from every line, pass 2 a second,
     and so on. `per_line` caps a line; `null` means no cap.
     - With `balance_area`, the quotas are brain ⌈N/2⌉ and VNC ⌊N/2⌋. In each pass a line gives its image from
       the area furthest below its quota.
     - If no remaining line can serve an area, its unmet quota moves to the other area.
     - The `reason` column records the pass, e.g. `22 match(es), picked 2; pass 2 (VNC)`.
7. **Excluded lines and output.** A line left without a pick becomes `excluded` (`mark_excluded`) if it would match
   without `exclude_images`. The stage then writes the TSV and the YAML summary. The TSV has one row per picked
   image, plus one row per line without a pick.

| Status | Meaning | Example `reason` (real receipts) |
|---|---|---|
| `selected` | Picked | `5 match(es), picked 1; pass 1 (Brain)` |
| `over_limit` | Qualifies, but comes after `max_lines` / `max_images` | `6 match(es); beyond max_images 5000` |
| `excluded` | Every match was already taken by an `exclude_images` receipt | `all 1 match(es) already selected by an exclude_images receipt` |
| `no_match` | Has MCFO images, but none pass the filters; the reason lists what exists | `available: 40x/m/Brainx5, 40x/m/VNCx6` (a 20x run) |
| `no_voxel_size` | Matches, but the metadata has no voxel size | `6 match(es) without voxel_size in the metadata` |
| `no_mcfo` | No merged MCFO images | `no merged MCFO images` |
| `not_found` | No line folder on S3 | `line not on S3` |

**Worked example:** `mcfo20x_5k`, from `receipts/choosing/mcfo20x_5k_20261204-153329.yaml`.
- **Candidates:** 15,463 lines. These are every `^(SS|MB|SL|LH|OL|VT|R)\d` folder on S3 that is not in the eLife
  table.
- **Line statuses:** 4,411 `selected`, 3,147 `over_limit`, 3,458 `no_match`, 4,361 `no_mcfo`, 86 `no_voxel_size`.
- **Images:** 5,000. 3,822 lines gave one and 589 gave two. Brain/VNC is 2500/2500.
- **Size and time:** 111 GiB of h5j to download. The select took 11 min with `parallel: 32`.

The other selects took 3 min (`mcfo20x_elife_2k`, 3,060 lines) and 6 min (`mcfo40x_5k`).

## 6. Stage 2: `download`

- **Input.** The stage reads the `selected` rows of the choosing receipt: the newest for `name`, or the one
  `--receipt` names. Each row already carries its S3 key and size, so there is no bucket listing.
- **Where files go.** Each stack goes to `download.dir/<S3 key>`, e.g.
  `downloads/Annotator Gen1 MCFO/R67A09/R67A09-20140626_19_A8-f-20x-brain-GAL4-unaligned_stack.h5j`. Downloads run
  in `download.parallel` threads.
- **Resuming.** A file already there with the expected size is skipped (`exists`). Any other file is written as
  `<file>.partial`, size-checked, then renamed. So a killed job never leaves a truncated file under the final name,
  and a rerun fetches only what is missing.
- **Smoke test.** `download.limit: N` downloads only the first N lines.
- **Receipt.** One row per line, with status `ok`, `exists`, `failed`, or `partly` (some of the line's files
  failed). The job exits non-zero if any line has status `failed` or `partly`.

## 7. Stage 3: `convert`

`process_one` converts each `selected` row of the choosing receipt in this order:

1. **Skip check.** If every output already exists, the volume is skipped (`exists`), unless `convert.overwrite` is
   set. If the stack was never downloaded, the status is `missing_h5j`.
2. **Decode** (`read_h5j`). An h5j file is HDF5 holding one H.265 video stream per channel, one frame per Z slice.
   PyAV decodes it into uint16 that holds the microscope's 12-bit values (0–4095). Channels marked `reference` are
   dropped. `force_three_channels` then makes C = 3: extra channels are dropped and missing ones zero-filled, with
   a warning.
3. **Voxel size.** Taken from the h5j attrs if present. Otherwise it comes from the metadata `voxel_size` column,
   e.g. `0.52x0.52x1.00` = X × Y × Z µm. The `voxel_size_source` attr records which one was used.
4. **Resample.** Only if `voxel_size_um` is set and differs from the source. `resample` runs per channel
   (`skimage.transform.resize`, linear, anti-aliased) on the 12-bit data and rounds back to uint16. Attrs record the
   source voxel size and shape, and the effective voxel size after the shape is rounded.
5. **Normalize.** Only if `normalize` is set. It computes the array from the 12-bit data, never from the
   reduced bit depth:
   - `clip`: `clip(raw, 0, clipmax) / clipmax`;
   - `percentile` and `minmax`: per channel, to 0..1;
   - `zscore`: per channel, `(raw - mean) / std` over the whole volume (nnssl's z-score).

   `dtype` sets how it is stored: float16 (default), float32, or uint8. With uint8, `[lo, hi]` maps linearly to
   0..255 and is clipped. `lo, hi` are 0, 1 for the 0..1 methods, and `u8_min`, `u8_max` for zscore (default
   −0.5, 31.375 = 1/8 sd per level). The attrs give `u8_scale` and `u8_offset`: `value ≈ u8 * u8_scale + u8_offset`.
6. **Bit depth** (`to_bits`), skipped when `write_raw: false`:
   - 8: uint8 `min(raw >> 4, 255)`;
   - 12: uint16, unchanged;
   - 16: uint16 `min(raw, 4095) << 4`.
7. **Write** (`writers.write`). Output is written under a `.partial` name and renamed when complete.

Around the volumes, the stage also does this:
- **Workers.** `convert.workers` volumes run in parallel, as processes with one Blosc thread each.
  - Each worker needs about 5 GB RAM for a 20x stack, so raise `--mem` along with `workers`.
  - A worker that dies (e.g. out of memory) shows up as `error:worker` in the receipt.
- **Stale zarrs.** Before converting, a zarr in `convert.out` that is not in the receipt is reported as
  `WARNING: … not in this receipt`. Nothing is deleted.
- **Outputs.** After the run, the stage writes the converted receipt and `<convert.out>/manifest.csv` with the same
  rows.
  - `manifest.csv` is rewritten on every run, so it lists that run's volumes.
  - The job exits non-zero if any volume errored or had no h5j.
- **Smoke test.** `convert.limit: N` converts only the first N rows.

**Zarr output.** All current sets use zarr. Each `<stem>.zarr` holds:
- **Arrays:** `volumes/raw` (C, Z, Y, X) unless `write_raw: false`, plus `volumes/raw_normalized` if
  `normalize` is set. Chunks are
  `(1, *convert.chunks)`, clipped to the volume; compression is Blosc zstd level 3 with bitshuffle.
- **Root attrs:**
  - `voxel_size_um` [x, y, z];
  - `publishing_name` (the line), `image_id`, `release`, `slide_code`, `objective`, `area`, `sex`;
  - `stack`, `alignment_space`, `source_s3_key`, `voxel_size_source`;
  - `bits`, `raw_value_max`, `raw_u8_shift` (8-bit only), all three only when raw is written;
  - `normalization`: the method and the values used (`low`/`high`, or `mean`/`std` for zscore, in 12-bit units),
    plus `u8_scale` and `u8_offset` for uint8;
  - the resampling attrs, when the volume was resampled.

`<stem>` is the h5j name without `_stack.h5j`, e.g. `R67A09-20140626_19_A8-f-20x-brain-GAL4-unaligned`. Aligned
stacks also lose `-aligned`. The TIFF and NIfTI layouts (nnU-Net per-channel files, ImageJ hyperstack) are
described in the README.

## 8. Receipts (provenance)

- **Naming.** `<receipts_dir>/<stage>/<name>_<YYYYmmdd-HHMMSS>.tsv`, plus a `.yaml` with the same stem. A `-2`
  suffix is added if two runs land in the same second. "Newest" means the latest timestamp for that exact `name`
  (`receipts.latest`).
- **YAML contents.** Each YAML has:
  - `stage`, `name`, `source` (null for a set config, from 0.3.0), `created`, `runtime_s` and `config_file`;
  - `tool`: the package version and, when the package runs from the submodule checkout, `git_commit` (with
    `+dirty` if there were uncommitted changes). From 0.3.0 the converted YAML also records `av`, `ffmpeg` and
    `libavcodec`, the decoder versions the arrays depend on;
  - `counts`;
  - the full resolved `config`.

  The downloaded YAML names the choosing receipt it used. The converted YAML names that choosing receipt and the
  newest downloaded receipt of its `name`; a version config that never ran `download` names its source's.
- **Tracing a dataset back.** Open the newest `converted/<name>_*.yaml`:
  - `choosing_receipt` is the exact image list;
  - `config` holds every setting;
  - `tool.git_commit` is the flylight-mcfo commit.

  Each zarr also carries its `image_id` and `source_s3_key`.
- **Every run leaves receipts**, smoke tests included. On 2026-12-14 the four MAE sets have full choosing receipts.
  Their downloaded and converted receipts come from 4-volume smoke tests (`limit: 4`), so each
  `datasets/flylight/<set>/test/` holds those 4 zarrs.
- **Re-selecting creates a new "newest".** Re-running `select` writes a choosing receipt that becomes the newest
  for that name. From then on, `download`, `convert`, and the `exclude_images` of any set selected later all use
  it. Pass `--receipt` (or a receipt path in `exclude_images`) to pin an older one.
- **Keep receipts in git.** They are the only record of how each dataset was built. The 2026-12-04 receipts are
  still untracked.

## 9. Running on Greene

**Environment.** The pipeline is CPU only and runs in `env/mcfo.ext3` (conda env `mcfo`, Python 3.11).
- **Build once:** `sbatch sbatch/env/mcfo_env_create_sbatch.sh`. It installs `flylight-mcfo[test]` editable, so
  code changes need no reinstall.
- **Add packages:** `PKGS="<pip args>" sbatch sbatch/env/mcfo_env_pip_sbatch.sh`.
- Both scripts set `PYTHONNOUSERSITE=1`. Without it, pip under `--fakeroot` would count the host `~/.local`
  packages as installed.

**Wrapper.** `sbatch/data/flylight_mcfo_sbatch.sh` runs `flylight-mcfo $STAGE $CONFIG` with the overlay mounted
read-only.
- **Env vars:**
  - `CONFIG` (required);
  - `STAGE`: `select|download|convert|all|show`, default `all`;
  - `SET`: space-separated `key=value` pairs, each passed as `--set`;
  - `RECEIPT`: a choosing receipt for download and convert.
- **Defaults:** partition `cs`, 8 CPU, 64 GB, 24 h, no GPU. Logs go to
  `sbatch/data/logs/flylight-mcfo-<jobid>.{out,err}`.
- Submit from the repo root and pass the account explicitly:

```bash
A=--account=torch_pr_61_tandon_priority
C=data_download_methods/configs/mcfo20x_5k.yaml
CONFIG=$C STAGE=show     sbatch $A sbatch/data/flylight_mcfo_sbatch.sh   # resolved config, in the log
CONFIG=$C STAGE=select   sbatch $A sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=$C STAGE=download sbatch $A sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=$C STAGE=convert  sbatch $A --cpus-per-task=16 --mem=128g sbatch/data/flylight_mcfo_sbatch.sh   # 12 workers x ~5 GB

# Smoke test after the real select: 4 volumes into the real folders (a full run later resumes past them)
CONFIG=$C STAGE=download SET="download.limit=4" sbatch $A sbatch/data/flylight_mcfo_sbatch.sh
CONFIG=$C STAGE=convert  SET="convert.limit=4"  sbatch $A sbatch/data/flylight_mcfo_sbatch.sh

# Fully separate trial: a different name, so the real set's receipts stay the newest. Keep receipts_dir
# (exclude_images names are looked up there); delete the trial_4 receipts afterwards.
CONFIG=$C STAGE=all SET="name=trial_4 select.max_images=4 convert.out=$SCRATCH/flylight_trial" sbatch $A ...

# Re-select from the cached metadata (lists only the candidate folders, so it takes minutes);
# see §11 before using this with s3_all
CONFIG=$C STAGE=select SET="select.offline=true" sbatch $A ...

# A version config (source: mcfo40x_5k) finds its source's choosing receipt itself: no RECEIPT needed.
# STAGE=all = download (fetches only missing h5j) + convert.
V=data_download_methods/configs/mcfo40x_z8_5k.yaml
CONFIG=$V STAGE=all sbatch $A --cpus-per-task=16 --mem=128g sbatch/data/flylight_mcfo_sbatch.sh
```

## 10. Recipe: a new dataset

1. **Copy a config.** Start from the closest config in `configs/`. Set a new `name` and
   `convert.out: datasets/flylight/<name>/test`. Dataset names must be unique across `datasets/{fisbe,synthetic,flylight}`.
2. **Check it** with `STAGE=show`.
3. **Run `select` alone and read the result.**
   - In the YAML `counts`: `lines_by_status`, `selected_by_area` / `_sex`, and `selected_bytes` (the disk the h5j
     will need).
   - In the TSV: the `reason` column for `no_match` rows.
   - Adjust the config and re-select until the counts look right. Only the newest receipt is used.
4. **Sets that must share no image:** select them one after another, each listing the earlier set names in
   `exclude_images`.
5. **Download, then convert.** For convert, set `--mem` to about 5 GB × `workers` plus headroom. Then check that
   `by_status` in the converted YAML is all `ok` / `exists`.
6. **Register the set.**
   - Add a row to `datasets/README.md` and write or update the dataset's record page in `md_guides/dataset/`.
   - Press **Refresh** in the web viewer.
   - Commit the config and the receipts.

**A new version of an existing set** (same images, other `bits` / `normalize` / `voxel_size_um` / `format`):
1. Write `configs/<new name>.yaml` with `name`, `source: <set name>`, `receipts_dir`, `download.dir` and a
   `convert` block with `out: datasets/flylight/<new name>/test` (`mcfo40x_z8_5k.yaml` is an example).
2. Check it with `STAGE=show`, then run `STAGE=all` (download is a no-op when the h5j are there).
3. Register it as in step 6 above.

## 11. Gotchas

- **Order across sets.** `exclude_images: [x]` uses x's newest choosing receipt at the moment of selection. So:
  - re-selecting x afterwards does not update sets already selected against it;
  - re-selecting x after y can make x overlap y.

  Select disjoint sets in a fixed order and don't re-select one casually.
- **Offline vs online with `s3_all`.**
  - Offline, the candidate list holds only the lines with cached metadata. The shuffle, and therefore the picks,
    differ from an online run with the same seed.
  - This is why `mcfo20x_r044_5k` must be selected online: it has to see the same line order as `mcfo20x_5k`.
  - With a fixed list (`elife`, `file`, `hg_hits`), offline sees the same candidates as online.
- **`downloads/` is shared.** It holds the metadata cache for every set and all the h5j stacks. Deleting it forces
  a full online scan and a full re-download.
- **What fails the filters.**
  - The 2013 20x screen images have a blank `channel_spec` (1 signal channel), so they fail the 3-colour filter.
  - `IS*` lines are 1-colour Chrimson-Venus images, not MCFO.
  - Some Omnibus Broad folders hold metadata but no stacks. They come out as `no_match` with "… stack is not on
    S3".
  - 40x MCFO exists only in the `Gen1 MCFO` release (R\*/VT\* lines), and those stacks are already about
    0.44 µm isotropic.
- **8 bits drop the low 4 bits.** Values step by 16 and raw < 16 becomes 0. The 12-bit source stays in
  `downloads/`, and `normalize` always works from the 12-bit data.
- **8-bit z-score clips the brightest voxels.** MCFO stacks are mostly background, so z is very skewed: on 40x
  stacks the 99.99th percentile is at z ≈ 33–46. The default range (z ≤ 31.375) saturates about 0.01–0.02 % of
  voxels at 255. Raise `u8_max` to keep more of the top, at the cost of coarser steps. It also keeps the background
  noise that `bits: 8` raw zeroes, so on 40x stacks it is ~119 MB per volume against 32 MB (`u8_min: 0`: ~74 MB).
- **`write_raw: false` sets have no `volumes/raw`.** The web viewer and the nnssl/nnU-Net conversion scripts
  read `volumes/raw`, so they cannot use such a set until they learn to read `raw_normalized`.
- **Rerunning with new settings skips finished volumes.** Changing `bits`, `normalize` or `chunks` and rerunning
  into the same `convert.out` skips every finished volume. Use a new `out`, or `--set convert.overwrite=true`.
- **File quota.** Each zarr chunk is one file, so small `chunks` multiply the file count. A 3 × 152 × 1024² volume
  at (128, 512, 512) is 28 files. `rechunk_zarr.py` rewrites existing arrays with larger chunks, losslessly.

## 12. Related

- [`flylight-mcfo/README.md`](../../flylight-mcfo/README.md): every config key and default, output formats,
  and notes on the bucket.
- [`data_download_methods/receipts/README.md`](../../data_download_methods/receipts/README.md): receipt columns.
- [`flylight_mae_sets.md`](flylight_mae_sets.md): the current four sets and the decisions behind them.
- [`himanshu.md`](himanshu.md): the deleted Himanshu-era sets. §4 compares the outputs with those of the old
  scripts; §6 has notes on the S3 metadata.
- [`datasets/README.md`](../../datasets/README.md): the dataset catalog and layout rules.
- [`ipynb/eda/h5j_specs.ipynb`](../../ipynb/eda/h5j_specs.ipynb): what the downloaded h5j stacks hold (12-bit, 0–4095, dimensions, voxel size), checked on every stack in `downloads/`.
