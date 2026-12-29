# FISBe 3D Image Viewer

Web scaffold for browsing and visualizing FISBe 3D microscopy volumes (Zarr, CZYX layout).

This repo is the `web/` submodule of
[neuroinfo_fruitfly](https://github.com/NeuronMorphology/neuroinfo_fruitfly). Paths such as `datasets/`, `metrics/`,
`downloads/`, `sbatch/`, `md_guides/`, `synthetic/` and `evaluate-instance-segmentation/` refer to that parent repo, and
commands that start with `sbatch` or `cd web/` run from its root. For a checkout elsewhere, set `FISBE_REPO_ROOT` to the
parent repo. Without `synthetic/simple_tubes` there, only the Synthetic tab is unavailable.

## Architecture

- **`client/`** — Vite + React + TypeScript frontend
- **`server/`** — FastAPI backend that reads Zarr volumes and serves 2D slices, MIPs, and downsampled 3D volumes

The API does not send full volumes to the browser; it extracts individual slices, maximum-intensity projections, or downsampled 3D volumes for interactive viewing.

For how a voxel becomes a pixel end-to-end — the server downsample/contrast pipeline, the vtk.js render path, and the client component/module breakdown (`VolumeViewer3D` + `vtkVolumeScene` + `VolumeControls`/`RangeSlider`) — see [`vizualize.md`](vizualize.md).

## Prerequisites

- Node.js 18+ (on Greene this is the `nvm` install at `/scratch/wmz2007/nvm`, loaded by the web SLURM scripts)
- Python 3.10+ (on Greene this is the base conda env inside the `webdev.ext3` overlay). PatchPerPix **instances** overlays also need `h5py` in that env, and raw `.h5j` stacks need `h5py` + PyAV (`av`; install with `PKGS=av sbatch sbatch/env/webdev_env_pip_sbatch.sh`, no web job running).
- Data under `datasets/<category>/<dataset>/` (`fisbe/completely`, `fisbe/partly`, `flylight/himanshu_20x`,
  `synthetic/simple_v2`, … — see `datasets/README.md`). **Datasets are discovered, not
  registered:** every `datasets/{fisbe,synthetic,flylight}/<dataset>/` holding `{train,val,test}/<name>.zarr`
  dirs is listed under its leaf name ([`server/services/sample_list.py`](server/services/sample_list.py)).
  `datasets/derived/` (`nnUNet_*`, `nnssl_*`, `biapy-*`) is not scanned; folders without split zarrs (`mips`)
  and half-built `*.zarr.partial` outputs are skipped. The raw FlyLight stacks `downloads/**/*.h5j` are listed
  too, as dataset **`h5j`** (see [Raw h5j stacks](#raw-h5j-stacks-dataset-h5j)). The scan runs at server start and when you press **Refresh** at the top of the
  sidebar (`POST /api/samples/refresh`); there is no periodic rescan. The sidebar shows 10
  samples per page with Previous / Next at the bottom. Next to the search box, a filter shows **All** /
  **With prediction** / **Without prediction** samples (with counts). It uses `has_predicted` for the
  selected prediction set, the same flag as the green dot. Voxel size comes from the zarr root attr
  `voxel_size_um` (0.44 µm isotropic if missing). Raw-only sets such as `himanshu` have no
  `gt_instances`. `1k_v1` and `1k_v1_u8` keep
  `volumes/raw` and `volumes/gt_instances` as symlinks into SquashFS images; the
  web job mounts those images read-only. `simple_v1` (synthetic tubes, section (9) of
  the sample list) works the same way: `web.sh` mounts the parts in
  `datasets/synthetic/simple_v1/source_sqf.txt` (20 images since rev 3; every array is inside them; without that
  file `web.sh` mounts `<dataset>/sqf/*.sqf`); training samples are stored without confetti. `simple_v2` (section (10)) is mounted the same way
  (another 20 images, 40 in total). Its raw
  is 4-bit (0..15), so the display stretches [0, max] instead of percentiles whenever a
  view's max is <= 15 (`services/volume_pipeline.py`).

## Running on NYU Greene (compute node — recommended)

**Do not run the viewer on a login node.** Reading and downsampling the ~1.4 GB FISBe
volumes is memory- and CPU-heavy; on a shared login node a large MIP/volume request
can OOM and take your SSH session down with it. Run both processes on a compute node
instead. On SLURM, the server stages opened samples onto `$SLURM_TMPDIR` (see
`WEB_STAGE_DIR`) and keeps a ~2 GiB Zarr chunk cache (`WEB_ZARR_CACHE_BYTES`) so
repeat / multi-channel reads stay on local SSD and in RAM.

The server runs **inside the Singularity `webdev` container** (its base conda env
carries `fastapi`/`uvicorn`/`zarr` — there is no login-node `.venv` to maintain). The
client runs on the host using `node` from `nvm`. A single SLURM job co-locates both on
one node so Vite's `/api` proxy works:

```bash
# from the repo root
sbatch sbatch/web/web.sh
```

Then find the compute node name and open a tunnel from your **laptop** (the job also
prints this line to `sbatch/web/web.out`):

```bash
squeue --me --name=web --states=R -o '%N'   # e.g. cs123
ssh -S none -N -L 9000:cs123:5173 wmz2007@login.torch.hpc.nyu.edu
```

Browse `http://localhost:9000`. Vite (port 5173 on the compute node) is forwarded to
local port `9000`; only that client port is tunneled — Vite proxies `/api` to the
server on the same node.

The SLURM scripts `npm run build` and serve the bundle with `vite preview` (same
`/api` proxy) — far faster over the tunnel than the unbundled dev server. Submit
with `WEB_DEV=1 sbatch sbatch/web/web.sh` (or `client.sh`) to get the
hot-reloading dev server instead.

**Tunnel gotchas (learned the hard way):**

- **Run this in a plain terminal** (macOS Terminal.app / iTerm), **not** the integrated
  terminal of Cursor/VS Code. Those editors' *auto port-forwarding* scans terminal
  output and open files for port numbers and binds them locally first, so your `ssh -L`
  loses the race with `bind: Address already in use` — even on a fresh, unused port.
  (Alternatively, disable `remote.autoForwardPorts` / `remote.restoreForwardedPorts`
  and clear the editor's Ports panel.)
- **Use a distinct local port** (here `9000`) rather than `5173`. If the editor is
  connected to the same login node it will already be forwarding `5173`.
- **`-S none`** forces a standalone connection, bypassing any `ControlMaster`
  multiplexing in your `~/.ssh/config` (which otherwise fails with
  `mux_client_forward: ... master forward request failed`).
- `-N` means the terminal just hangs with no prompt — that's correct; it's holding the
  tunnel open. Leave it running.

One-time setup on the node (client deps): `cd web/client && npm install`. The server
container needs no install step. Vite is launched with `--host` so the login node can
reach it through the tunnel.

### Splitting server and client across nodes (advanced)

`sbatch/web/server.sh` and `sbatch/web/client.sh` run the two halves as separate jobs.
Because they land on different nodes, tell the client where the server is:

```bash
sbatch sbatch/web/server.sh                       # note its node, e.g. cs200
VITE_API_TARGET=http://cs200:8000 sbatch sbatch/web/client.sh
```

## Quick start (local machine)

### Terminal 1 — API server

```bash
cd web/server
python -m venv .venv # just need to be done once on setup
source .venv/bin/activate
pip install -r requirements.txt # just need to be done once on setup
DATASETS_ROOT=../../datasets uvicorn main:app --reload --port 8000
```

### Terminal 2 — Frontend

```bash
cd web/client
npm install # just need to be done once on setup
npm run dev
```

## Tests

`tests/` covers `server/services/`. Tests that need zarr 3, PyAV or real data skip themselves elsewhere. From this repo:

```bash
python -m pytest            # or: python -m pytest -m "not data"
```

All of them run in the `webdev` overlay, from the neuroinfo_fruitfly root:
`ENV=webdev TESTS=web/tests sbatch sbatch/tests/pytest_sbatch.sh`. The client has no test runner; check it with
`npm run build` in `client/`.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `FISBE_REPO_ROOT` | `../..` (the folder holding `web/`) | The neuroinfo_fruitfly checkout. All other repo-relative defaults below start from it. |
| `DATASETS_ROOT` | `../../datasets` | Data root. Samples are discovered under `DATASETS_ROOT/{fisbe,synthetic,flylight}/<dataset>/{train,val,test}/*.zarr` (`datasets/derived/` is not scanned); dataset names are the leaf folder names, unique across categories. See `datasets/README.md`. |
| `FISBE_ROOT` | `$DATASETS_ROOT/fisbe/completely` | Root for the `completely` dataset (`train/`/`val/`/`test/`). |
| `FISBE_MIPS_ROOT` | `$FISBE_ROOT/../mips` | FISBe MIP PNGs (`<dataset>/<split>/<name>.png`). |
| `SAMPLE_LIST_PATH` | `../../evaluate-instance-segmentation/assets/sample_list_per_split.txt` | Legacy split record, used only for (dataset, split) pairs with no volumes on disk (e.g. `1k_v1`, `synth_vh`), so old runs' metrics still group in the Aggregate / Instance sizes tabs. Never feeds the sidebar. |
| `BIAPY_RESULTS_BASE` | `../../biapy_work_folder/results` | Primary BiaPy results base (also used for legacy bare prediction-set ids) |
| `BIAPY_RESULTS_BASES` | `biapy_work_folder/results:metrics/biapy` | Colon-separated list of bases scanned for BiaPy prediction sets (any run dir containing a `per_image_instances` folder). Default includes train-eval runs under `metrics/biapy` alongside `biapy_work_folder/results`. |
| `BIAPY_RESULT_ROOT` | `../../biapy_work_folder/results/train_3d_instance_segmentation/results/train_3d_instance_segmentation_1` | Default prediction set (used when the client doesn't pick one) |
| `PPP_EXPERIMENTS_BASE` | `../../metrics/ppp` | Base dir scanned for PatchPerPix prediction sets. Matching `{val,test}/processed/` (numinst) and `{val,test}/instanced/` (instances) leaves are merged into one logical set per ckpt/params. Matches PPP SLURM `--root ../../metrics/ppp`. |
| `NNUNET_RESULTS_BASE` | `../../metrics/nnunet` | Base dir scanned for nnU-Net / nnssl-MAE instance sets (`services/nnunet_loader.py`): `<exp>/{val_tune,test}/<setting>/pred/<case>.zarr` (`volumes/pred_instance`) from `nnunet_work_folder/decode_instances.py`, scores from `eval_rm<rm>/*.toml`. `val_tune` + `test` (+ `<dataset>`) of one setting merge into one set `nnunet:<exp>/<setting>`. Lists test settings plus the best val setting (top of `val_tune/ranking_rm<rm>.csv`) per experiment. Folders named `oracle*` are listed under **Oracle**. |
| `NNUNET_HIDE_EXPS` | `oracle,oracle_r2` | Comma-separated experiment folders under `NNUNET_RESULTS_BASE` that are not listed (ids still resolve). Default hides the 2026-11-20 val-only oracles that `metrics/oracle` reproduces; `oracle_r3` (radius 3, only copy) stays. |
| `ORACLE_RESULTS_BASE` | `../../metrics/oracle` | GT oracles from `nnunet_work_folder/gt_oracle.py`: `{val,test}/<variant>/pred/<case>.zarr`, same files as an nnU-Net setting without the experiment level. One set per variant, id `oracle:<variant>`; `gt` (scored straight from the GT, no `pred/`) is not listed. |
| `NNUNET_WEB_RM` | `1500` | Which `eval_rm<rm>` score TOMLs the metrics panel / heatmap read for nnU-Net and oracle sets. |
| `NNUNET_SHOW_VAL_GRID` | `0` | `1` lists every validation-grid setting of every nnU-Net experiment (default: frozen/best only). |
| `WEB_STAGE_DIR` | `$SLURM_TMPDIR/fisbe_web_stage` when under SLURM; else unset | Lazy copy-on-first-open for FISBe zarrs and prediction TIFF/HDF onto node-local SSD. Set to empty to disable. `sbatch/web/web.sh` exports this explicitly. |
| `WEB_ZARR_CACHE_BYTES` | `2000000000` (~2 GiB) | Process-wide Zarr chunk cache (`CacheStore`) so concurrent raw/RGB/GT reads reuse decompressed Blosc chunks. |
| `SYNTH_PREVIEW_DIR` | `$SLURM_TMPDIR/synth_preview` under SLURM, else `web/.synth_preview` | Where the **Synthetic** tab writes generated previews (`<id>.zarr`, `<id>_mip.png`, `<id>.json`). |
| `SYNTH_PREVIEW_KEEP` | `5` | Newest previews kept on disk; older ones are deleted after each generation. |
| `SYNTH_PRESET_DIR` | `synthetic/simple_tubes/presets` | Where **Save preset** writes `<name>.json` (read by `generate.py render --params-json`). |
| `H5J_ROOT` | `../../downloads` | Scanned for `**/*.h5j` (the flylight-mcfo download cache); each stack is sample `<stem>` of dataset `h5j`, split `test`. |
| `H5J_CACHE_DIR` | `$SLURM_TMPDIR/h5j_cache` under SLURM, else `web/.h5j_cache` | Where an opened h5j is decoded to (`<hash>_<stem>.zarr`, uint16, all channels). |
| `H5J_CACHE_KEEP` | `12` | Decoded stacks kept on disk (most recently opened); older ones are deleted. |


## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Liveness check |
| `GET` | `/api/prediction-sets` | List available prediction sets across models. Each carries a `source` (`biapy` \| `ppp` \| `nnunet` \| `oracle`), `kind`, and the picker fields `folder` (repo-relative results folder), `folder_name`, `setting`, `splits` (e.g. `["val","test","himanshu_20x_2k"]`) and `best_val`; BiaPy run dirs, PatchPerPix `numinst`/`instances` overlays, nnU-Net decoded instances and GT oracles. |
| `GET` | `/api/samples` | List samples with `split`, `dataset`, path status; `has_predicted` is scoped to `prediction_set` when set (dataset-aware for colliding stems) |
| `GET` | `/api/samples/{name}/meta` | Volume shapes, dtypes, and `voxel_size_um` `[vx,vy,vz]` µm (X,Y,Z). **Required** `dataset` query param. Optional `prediction_set`. `gt_instances` is `null` when absent (himanshu). Also `channel_kinds` (`signal`/`reference` per raw channel; h5j only), `raw_units` `{scale, label, max}` (stored raw → raw units for the linear window), `h5j` (source stack, pixel formats, per-channel min/max/p99.9; h5j only) and `paired` (the same image in other datasets: an h5j and its converted zarrs). The first meta request of an h5j decodes it (~5–20 s). |
| `GET` | `/api/samples/{name}/metrics` | Scoring metrics (`dataset` required; `prediction_set` selects the run): curated **FISBe leaderboard** (`leaderboard`: S · avF1 · C · clDiceTP · tp · FS · FM · nPred · nGT), plus raw `tests/metrics` TOML and CSV. |
| `GET` | `/api/aggregate-metrics` | Samples × metrics matrices for one prediction set (`prediction_set`, `threshold`), partitioned into `groups["{split}/{dataset}"]` (e.g. `test/completely`, `test/synth_vh`, `test/himanshu`) plus `groupOrder`. |
| `GET` | `/api/samples/{name}/slice.png` | 2D slice (`dataset` required; `volume`, `channel`, `axis`, `index`; raw: `display`, `vmin`, `vmax`) |
| `GET` | `/api/samples/{name}/mip.png` | Maximum-intensity projection (`dataset` required; `volume`, `channel`; raw: `display`, `vmin`, `vmax`). `volume=raw&channel=all` → RGB raw MIP; `volume=gt&channel=all` → merged colored GT MIP when GT exists. |
| `GET` | `/api/samples/{name}/volume.bin` | Downsampled 3D volume (`dataset` required; `volume=raw\|gt\|predicted`, `channel`, `max_size`, `prediction_set` for predicted; raw: `display`, `vmin`, `vmax`). Headers include `X-Voxel-Size-Um` (original voxel µm; client multiplies by downsample factor for VTK spacing). |
| `GET` | `/api/synth/schema` | Synthetic tab knobs: every generator field with section, label, help, bounds; built-in and saved preset names. |
| `GET` | `/api/synth/presets/{name}` | Full geometry / render / noise values of a built-in (`simple_v1`, `simple_v2`) or saved preset. |
| `POST` | `/api/synth/presets` | Save knob values as `SYNTH_PRESET_DIR/<name>.json` (`409` if it exists and `overwrite` is not set). Returns the path and the `generate.py` / sbatch commands. |
| `POST` | `/api/synth/preview` | Start generating one sample from `{preset, seed, index, geometry, render, noise}` (`400` on a bad knob, `409` while one runs). Returns `job_id`. |
| `GET` | `/api/synth/preview/{job_id}` | `running` (with `elapsed_s`), `done` (with stats, timings, resolved parameters) or `error`. The preview is then sample `{job_id}` of dataset `synth_preview` for the endpoints above. |
| `GET` | `/api/samples/{name}/synth_params` | Seed, index and generator parameters stored with a `simple_v1` / `simple_v2` sample (`dataset` required; `404` for other data). |

### Physical voxel size (µm)

3D VTK spacing and 2D ortho/MIP CSS aspect ratios use physical voxel size so
volumes match biological shape (including Gen1 Z anisotropy).

| Source | `voxel_size_um` `[vx, vy, vz]` |
|--------|-------------------------------|
| Zarr root attrs | Used when present (`synth_*` writes them; `flylight-mcfo` writes them from the h5j; the `h5j` decode cache copies the h5j `voxel_size`) |
| `completely` / `partly` / synth fallback | `[0.44, 0.44, 0.44]` |
| `himanshu` fallback | `[0.461122, 0.461122, 0.7]` (Gen1 default) |

Himanshu regenerate (the first 10 lines of the 20x set; other sets: `md_guides/dataset/himanshu.md` §4):

```bash
CONFIG=data_download_methods/configs/himanshu_20x.yaml STAGE=all SET="select.max_lines=10" \
  sbatch sbatch/data/flylight_mcfo_sbatch.sh
```

The **3D Viewer** tab loads downsampled raw data from FISBe Zarr and, when available, overlays predicted instances (`volume=predicted`) from the selected prediction set. BiaPy sets are loaded via `server/services/biapy_results.py`; PatchPerPix sets via [`server/services/ppp_loader.py`](server/services/ppp_loader.py). A dispatcher ([`server/services/predictions.py`](server/services/predictions.py)) routes each request to the right loader by the set's `source`. Drag or use arrow keys to rotate the view.

### Aggregate tab

The **Aggregate** tab renders **one heatmap per FISBe split × dataset** for the
selected prediction set (e.g. **Test · completely**, **Val · synth_vh**,
**Test · himanshu**). It ignores the sidebar selection (and hides the
per-sample **Scoring Metrics** column, which would be redundant). Empty
tables are omitted in the UI. The sidebar dataset picker lists every dataset
found on disk; GT overlays are hidden when `gt_instances` is missing.

Grouping uses namespaced PPP sample IDs `{dataset}/{stem}` plus split membership
from the disk scan (and `SAMPLE_LIST_PATH` for datasets whose volumes are gone). Row labels are **stem only** (dataset is in
the table title). On disk, evaluated tomls live under
`evaluated/.../<dataset>/<stem>_vote_instances*.toml`.

Columns are the **FISBe website leaderboard** set
(S · avF1 · C · clDiceTP · tp · FS · FM · nPred · nGT),
defined once in [`server/services/fisbe_metrics.py`](server/services/fisbe_metrics.py) and
shared with the Scoring Metrics panel. Pipeline keys on disk differ — see the conversion
table in `md_guides/web/web_fisbe_metrics.md` and
`evaluate-instance-segmentation/docs/METRICS.md`.
Add or drop a column by editing `FISBE_LEADERBOARD_SPECS`; the client renders whatever
the endpoint lists. Specs may set `color_scale: false` (API field `colorScale`) so a
column is shown as plain numbers; **nPred** / **nGT** use that.

**Each colour-scaled column uses its own min/max within that table**, since the metrics
span different ranges — a shared 0–1 scale would flatten some columns. Cell colour is
therefore only comparable *within* a column of one table, never across columns or
tables; the tooltip carries the exact value. A column whose samples are all equal
renders mid-ramp. Count columns with `colorScale: false` skip the ramp. PPP **numinst**
sets produce empty groups (voxel CSV only); BiaPy and PPP **instances** sets populate
the heatmaps when eval TOMLs / summary rows are present.

Each table closes with its own **mean / median** rows (endpoint field
`groups.<name>.summary`, with `summary.n` giving how many samples each statistic was
taken over). They are *derived* rows rather than samples, so they are excluded from
colour normalisation and render as plain unfilled numbers below a rule.

### Synthetic tab

Tune the synthetic tube generator (`synthetic/simple_tubes`, guide
`md_guides/dataset/simple_v2_generation.md`) and look at
the result before building a dataset.

- **Knobs** (left): every `GeometryParams` / `RenderParams` / `NoiseParams` field, grouped as Volume,
  Neurons, Paths, Branching, Thickness, Brightness, Haze, Blobs, Confetti, Advanced. Labels, help text
  and bounds live in `FIELD_META` in [`server/services/synth_preview.py`](server/services/synth_preview.py);
  a field the generator gains later shows up under Advanced on its own. Knobs that differ from the
  loaded preset are marked and can be reset one by one.
- **Start from** a built-in preset (`simple_v1`, `simple_v2`), a saved preset, or **Load from selected
  sample**: the seed, index and parameters stored with the `simple_v1` / `simple_v2` sample selected in
  the sidebar (its root attrs, or `datasets/synthetic/<dataset>/meta/<name>.json` for the val/test skeletons).
  Regenerating it gives the stored volume byte for byte.
- **Generate** runs the real generator (`render.make_sample`) in a separate worker process
  ([`server/services/synth_worker.py`](server/services/synth_worker.py)), one sample at a time. Same seed
  and index with one knob changed = the same sample with only that change, since geometry and noise use
  separate random streams. A full 400 × 600 × 600 volume takes about 15–25 s (generator ~8–10 s, writing
  and stats a few seconds). **Random** draws a new index (new sample, same knobs). **Bake confetti** is a
  preview switch (on = as val/test); builds set confetti per split.
- **Result** (right): the preview opens in the normal 3D and slice viewers (raw channels, GT overlay,
  MIP strip) as sample `<id>` of the hidden dataset `synth_preview`. The last 5 previews stay available as
  chips; **knobs** puts a preview's settings back into the panel. Stats: neurons placed vs. target
  (redraws, skipped), foreground and overlap fractions, the share of foreground left by the PatchPerPix
  `gt_fg_rm_5` opening with ball(1) (thin tubes vanish there and are under-sampled as crop centres;
  computed on the voxel list and checked equal to the stored array), haze / blob / confetti summary, a
  per-channel histogram of raw levels 0–15, and a per-neuron table.
- **Save preset** writes `synthetic/simple_tubes/presets/<name>.json` (every knob except confetti).
  Build a dataset from it with
  `DATASET=<name> PARAMS_JSON=synthetic/simple_tubes/presets/<name>.json sbatch sbatch/ppp/prep/simple/generate_simple_sbatch.sh`,
  or render directly with `python -m synthetic.simple_tubes.generate render --params-json <file> …`.
  **Copy JSON** puts the same content on the clipboard.

Needs `scipy` in the `webdev` overlay (installed 2026-11-28).

### Raw h5j stacks (dataset `h5j`)

Shows the FlyLight stacks `flylight-mcfo download` fetched, as they are before `convert`, next to the zarrs
made from them (`mcfo20x_5k`, `mcfo20x_r044_5k`, …). Code: [`server/services/h5j_source.py`](server/services/h5j_source.py).

- **Listing.** Every `H5J_ROOT/**/*.h5j` (default `downloads/`) is a sample of dataset `h5j`, split `test`,
  named like its converted zarr (`…-unaligned_stack.h5j` → `…-unaligned`). If two release folders hold the
  same stack, the first in sorted order is listed. Refresh rescans.
- **No preprocessing.** On first open the stack is decoded with the same PyAV loop as
  `flylight_mcfo.h5j.read_h5j`, but every channel is kept: 12-bit values (0–4095) in uint16, native grid
  and voxel size from the h5j, no bit shift, no resampling, no normalization. The reference channel is kept
  too, stored last, so the channel buttons read **R G B Ref** and **All** shows the same 3 signal channels as
  the converted zarr. The decode goes to a cache zarr in `H5J_CACHE_DIR` (node-local SSD under SLURM): about
  5–7 s for a 20x stack, after that the h5j reads like any zarr. The footer gives the source path, pixel
  format and per-channel min–max (p99.9).
  `tests/test_h5j_source.py` checks that `min(decoded >> 4, 255)` equals the `mcfo20x_elife_2k`
  zarr byte for byte.
- **Switching.** Above the viewers, **Same image:** lists the h5j and every zarr of that image (`meta.paired`:
  same name, or the zarr's `source_s3_key` attr). Switching keeps the view mode, axis, channel, display
  settings and 3D camera, and moves the slice to the same physical plane (µm), so `r044` (0.44 µm, resampled)
  lands on the plane the 20x h5j showed. The sidebar follows the selection.
- **Intensity.** **Auto** is the usual per-image percentile stretch, which makes an h5j and its uint8 zarr look
  almost the same. **Linear (12-bit units)** maps a fixed window `[vmin, vmax]` in 12-bit values, with uint8
  `raw >> 4` zarrs shown ×16. A voxel then has the same grey in both, so the dropped low 4 bits and clipping
  show (h5j ≥ zarr, by at most `15 / (vmax − vmin) · 255` grey levels). The window is shared by the slice
  and 3D tabs and kept across samples. On an h5j, Linear starts at `[0, p99.9]`; **Fit to p99.9** resets it.

### Selecting a prediction set

`/api/prediction-sets` merges sets from every model source, so you can compare predictions across setups. The picker above the viewer tabs (`components/PredictionSetPicker.tsx`) has two dropdowns:

- **Predictions** — one row per results folder, named as on disk (`metrics/nnunet/<exp>` → `<exp>`, `metrics/biapy/<run>` → `<run>`, `metrics/oracle` → `oracle`), grouped **BiaPy** / **PatchPerPix** / **nnU-Net** / **Oracle (from GT)**. Hover for the full path.
- **Decode** — the sets inside that folder: `<setting> (<splits>)`, plus `· best val` for the top of the folder's validation ranking. nnU-Net lists settings decoded on test first, then dataset-only, then the val-only best. Disabled when the folder has one set.

Switching folders keeps the same decode setting when the new folder has it (e.g. flip `fisbe502_sgdds_scratch` / `_rep2` / `_rep3` at `final_ct_f04_c05_m100`). The overlay, metrics, Aggregate and Instance sizes tabs follow the selected set. The set marked `default` (a BiaPy set matching `BIAPY_RESULT_ROOT`, else the first BiaPy set) is selected on load.

- **BiaPy** — every run directory under each path in `BIAPY_RESULTS_BASES` (default: `biapy_work_folder/results` and `metrics/biapy`) with a `per_image_instances` folder. Set ids are repo-relative so the two trees do not collide. The picker folder is the top-level run folder (`metrics/biapy/<run>`), the decode entry BiaPy's run dir inside it (`<run>/results/<run>_0`). Runs without `per_image_instances` (training-only, cancelled) are not listed. Rendered as per-neuron coloured instance labels.
- **nnU-Net / Oracle** — see `NNUNET_RESULTS_BASE` and `ORACLE_RESULTS_BASE` above (`services/nnunet_loader.py`).
- **PatchPerPix** — every experiment under `PPP_EXPERIMENTS_BASE` (default `metrics/ppp`). Matching leaves under `val/` and `test/` (same ckpt / VI params) are **merged into one logical prediction set**, so both FISBe splits appear on one page:
  - **numinst** — the per-voxel overlap-count map (`{test,val}/processed/<ckpt>/<stem>.zarr` → `volumes/pred_numinst`, `(3, Z, Y, X)` = P(0/1/2+ instances)). This is a foreground/count probability map, **not** per-neuron labels, so it renders as a two-colour foreground (argmax of the count channels: **single = cyan**, **overlap = magenta**). Streamed in Z-blocks so the ~0.5 GB float16 volume is never fully loaded. Voxel metrics come from `<stem>_pred_metrics.csv` beside the zarr. Dropdown label: `{exp} · ckpt {N} · numinst`. Set id: `ppp-numinst:{exp}/processed/{ckpt}` (no split segment).
  - **instances** — the final vote-instances labels (`{test,val}/instanced/.../<stem>.hdf` → dataset `vote_instances`), coloured per neuron like the BiaPy/GT overlays. **Requires `h5py`** in the `webdev` overlay. List-mode runs may nest HDFs under `{dataset}/` (e.g. `completely/`); set ids and the matching `evaluated/...` leaf omit that segment. Instance scores come from the matching `evaluated/...` TOML/`summary.csv` when present. Dropdown label encodes ckpt + VI params, e.g. `{exp} · ckpt 70000 · instances · th0.3 · mws=T · skel=T` (Layer B adds `CCS=T/F`). Set id: `ppp-inst:{exp}/instanced/{ckpt}/{params…}` (no split). Legacy ids that still embed `val/` or `test/` resolve to the same merged set.

When a stem exists under both leaves (e.g. older mixed dumps under `test/` plus a routed `val/` leaf), the loader prefers the root matching the sample’s FISBe split from the sample list. The Predictions dropdown scopes `has_predicted` and Aggregate rows to the selected logical set (union of both splits).

## Follow-ups (not in scaffold)

- Full-resolution in-browser 3D volume rendering (tile streaming)
- PatchPerPix instance scores: FISBe leaderboard names via `leaderboard`; raw TOML/`summary.csv` keys remain in the lower Scoring Metrics sections (see `md_guides/web/web_fisbe_metrics.md`)
- Authentication and production deployment
