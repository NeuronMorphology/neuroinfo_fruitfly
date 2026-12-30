# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A research workspace for **instance segmentation of fruit-fly (Drosophila) neurons** from the
[FISBe](https://kainmueller-lab.github.io/fisbe/) light-microscopy dataset, run on **NYU Greene HPC**.
The end goal (see Goal in `README.md`) is: segment FISBe / MCFO volumes into individual neurons →
skeletonize → run NBLAST. There is no single application here; it is a collection of
independently-runnable subprojects that share the FISBe data and the HPC environment.

The three things actually being worked on:
1. **PatchPerPix** (`PatchPerPix-novabro/`, submodule) — proposal-free instance segmentation. Has its own detailed
   architecture guide: **read `PatchPerPix-novabro/CODEBASE.md` before touching anything under `PatchPerPix-novabro/`.**
2. **BiaPy** (`biapy_work_folder/`) — off-the-shelf 3D instance-segmentation workflow driven by a YAML config.
3. **Web viewer** (`web-viewer/`, submodule) — FastAPI + React app for browsing FISBe Zarr volumes and overlaying
   model predictions. Has its own `web-viewer/README.md`.

Supporting code: data download/prep scripts, FISBe EDA notebooks (`ipynb/`), skeletonization
(`create_skeleton.py`, `skeletons/`), and the `evaluate-instance-segmentation`/`fisbe` eval repos.

## HPC execution model (read this first)

**Nothing GPU-bound runs on a login node or in a bare shell.** Work runs inside **Singularity
containers** with a CUDA `.sif` image plus a per-project **ext3 overlay** that carries a conda env.
This is the single most important convention in the repo.

- CUDA image: `/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif`
- Overlays live in `env/` (gitignored): `ppp.ext3` (conda env `ppp`), `BiaPy_env.ext3`
  (conda env `BiaPy_env`), `webdev.ext3`, `mcfo.ext3` (conda env `mcfo`, CPU-only, flylight-mcfo),
  plus generic `overlay-15GB-500K.ext3`.
- Activation pattern inside every container: `source /ext3/env.sh; conda activate <env>`.

Canonical launch (from `sbatch/ppp/ppp_sbatch.sh`):

```bash
singularity exec --nv --overlay env/ppp.ext3:ro \
  /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh; conda activate ppp; cd PatchPerPix-novabro/experiments/; \
    python3 -u run_ppp.py --setup setup01 \
      --config flylight/setups/setup01/configs/base/default_train_code_l40s.toml \
      -d train validate_checkpoints predict decode label evaluate \
      --app flylight --root ppp_experiments --test-checkpoint last'
```

SLURM jobs are under `sbatch/` (`ppp/`, `biapy/`), each pairing a `*_sbatch.sh` with its
`.out`/`.err`. Account `torch_pr_61_general`, typically `--gres=gpu:1`. To install packages into an
overlay, mount it writable with `--overlay env/<x>.ext3:rw --fakeroot` (no `--writable-tmpfs` — on
apptainer 1.5.1 that combo is rejected and plain `:rw` hits "upper dir not writable"). The ppp sbatch also
backgrounds an `nvidia-smi ... -l 1 > gpu_usage_log.csv` GPU-utilization logger — keep that when
copying the pattern (NYU partitions cancel low-utilization jobs).

To submit: `sbatch sbatch/ppp/ppp_sbatch.sh`. The script paths are relative to the **repo root**, so
submit from `/scratch/wmz2007/neuroinfo_fruitfly`, not from inside `sbatch/`.

## PatchPerPix

**On hold since 2026-11-20.** The code stays here, but the PPP data and results moved to
`/archive/wmz2007/ppp/` (see its `README.md`; `/archive` is only mounted on `dtn011`/`dtn012`).
`metrics/ppp_summaries/` keeps the run summaries and `env/ppp.ext3` stays. The PPP-prepared shards
(`fisbe/sqf/1k_v1.1`, `swc2img_1k_v1`), simple_v1 and the `raw_normalized` arrays in completely/partly were
deleted — regenerate them before resuming.

**PPP reads `datasets/` directly** (since 2026-12-03): configs name datasets (`train/val/test_datasets`) under
`[data] datasets_root`, resolved by `PatchPerPix-novabro/experiments/flylight/dataset_paths.py` (bash: `dataset_dir`).
PPP-packed shards go to `<dataset>/sqf/ppp/`, fg-point CSVs to `datasets/derived/fg_points/<name>/`. The old
`fisbe/` symlink shim was deleted 2026-12-03; `fisbe/...` paths survive only in records (old configs are remapped at load).

**Forks as submodules.** `PatchPerPix-novabro/` → `NovaBro/PatchPerPix-novabro`, branch `fisbe`
(`upstream` = Kainmueller-Lab/PatchPerPix), `nnssl-novabro/` → `NovaBro/nnssl-novabro`, branch `fisbe-mae`
(`upstream` = MIC-DKFZ/nnssl; holds our `FISBeMAETrainer`), and `BiaPy-novabro/` → `NovaBro/BiaPy-novabro`, branch
`master` (`upstream` = BiaPyX/BiaPy; holds our preprocessing split, zarr GT writing, dice and Soft Skeleton Recall
losses). Fresh clone: `git submodule update --init`. To change fork code, commit and push inside the submodule first,
then commit the updated gitlink (`git add PatchPerPix-novabro`) in this repo. The web viewer (`web-viewer/`, below) and
`flylight-mcfo/` are submodules too, but our own code rather than forks. `env/ppp.ext3` / `env/nnssl.ext3` /
`env/BiaPy_env.ext3` install them editable from these folders (`sbatch/env/reinstall_editable_sbatch.sh` repoints
them after a move).

`PatchPerPix-novabro/CODEBASE.md` is the authoritative architecture reference (pipeline, file call-graph,
TOML config sections, per-script function tables). Do not duplicate it here. Key facts to know up front:

- Install once: `cd PatchPerPix-novabro && pip install -e .` (registers the `PatchPerPix` package so
  `experiments/run_ppp.py` can import it).
- **Pin `pycuda<=2024.1.2` in the `ppp` overlay** (env is Python 3.9; pycuda 2025.1+ dropped 3.9
  support). With a newer pycuda the `label`/`vote_instances` step dies importing `pycuda.autoinit`
  (`TypeError: unsupported operand type(s) for |` in `compyte/dtypes.py`) → `child process died`.
- One entry point, `experiments/run_ppp.py`, driven by `-d/--do` task list:
  `train validate_checkpoints predict decode label evaluate`. It dynamically imports
  `experiments/flylight/setups/setup01/{train,predict_no_gp,decode}.py` by naming convention.
- Config is TOML; the active one is
  `experiments/flylight/setups/setup01/configs/base/default_train_code_l40s.toml`. Experiment outputs go under
  `experiments/ppp_experiments/<exp_id>/` (gitignored), each with its own `config.toml`.
- Resume / re-run a specific experiment with `-id ppp_experiments/<exp_id>` (optionally
  `--run_from_exp`, `--checkpoint <N>` or `--test-checkpoint last`).
- Data prep is a separate one-time step:
  `python PatchPerPix-novabro/experiments/flylight/prepare_fisbe_for_ppp.py --datasets-root datasets --datasets completely --opening-radius 1`
- The learning side (PyTorch + gunpowder, in `experiments/`) and the assembly side (CUDA graph
  algorithm, in `PatchPerPix-novabro/PatchPerPix/vote_instances/`) communicate **only through Zarr files on disk**.

## FlyLight MCFO data (flylight-mcfo)

The FlyLight MCFO sets (`datasets/flylight/mcfo20x_elife_2k`, `mcfo40x_5k`, `mcfo20x_5k`, `mcfo20x_r044_5k`; the
older `himanshu*` / `mcfo20x_{brain,vnc}_1k` sets were deleted 2026-12-04) are selected, downloaded and converted by
**`flylight-mcfo/`**, a pip-installable package kept as a submodule (`NeuronMorphology/flylight-mcfo`) so it can be
shared on its own; its `README.md` is the config reference. One YAML config per set in
`data_download_methods/configs/`; each stage (`select` → `download` → `convert`) writes a receipt to
`data_download_methods/receipts/{choosing,downloaded,converted}/`. Run it through
`sbatch/data/flylight_mcfo_sbatch.sh` (`CONFIG=… STAGE=…`) inside `env/mcfo.ext3`; build that overlay with
`sbatch/env/mcfo_env_create_sbatch.sh` and add packages with `sbatch/env/mcfo_env_pip_sbatch.sh` (both set
`PYTHONNOUSERSITE=1`, else pip under `--fakeroot` counts the host `~/.local` packages as installed).
Line lists: `data_download_methods/cell_split/` (eLife 98405 table, HG hits CSV) and the pinned `*.tsv` lists.
How the pipeline works (stages, receipts, running it, gotchas): `md_guides/dataset/data_download_pipeline.md`.
Dataset record: `md_guides/dataset/flylight_mae_sets.md` (current sets; no image in two sets via `select.exclude_images`,
round-robin over lines via `select.max_images`); `md_guides/dataset/himanshu.md` for the deleted sets.

## BiaPy

YAML-config-driven workflow. The runner is [`biapy_work_folder/run_biapy-py.py`](biapy_work_folder/run_biapy-py.py),
launched via [`sbatch/biapy/biapy-py_sbatch_chain.sh`](sbatch/biapy/biapy-py_sbatch_chain.sh) with configs under
`biapy_work_folder/configs/`. Active run outputs go to `metrics/biapy/`; legacy outputs may live under
`biapy_work_folder/results/`. Data prep:

```bash
python biapy_work_folder/biapy_prep_main.py -o datasets/derived/biapy-channel-scale-zarr ...
```

Outputs under `metrics/biapy/...` and `biapy_work_folder/results/...` are consumed by the web viewer.

## Web viewer

`web-viewer/` is a submodule of `NeuronMorphology/web-viewer`, branch `main`: commit and push inside `web-viewer/` first, then commit
the gitlink here (`git add web-viewer`). It finds this repo as its parent folder (override: `FISBE_REPO_ROOT`); the job scripts
(`sbatch/web/`), `md_guides/web/` and `synthetic/simple_tubes` (Synthetic tab) stay here. See `web-viewer/README.md`. Two processes:
- `web-viewer/server/` — FastAPI; reads Zarr and serves slices/MIPs/downsampled volumes (it never ships
  full volumes to the browser). Run: `uvicorn main:app --reload --port 8000`. Configured via
  `DATASETS_ROOT`, `BIAPY_RESULT_ROOT` env vars (`web-viewer/server/config.py`). Datasets are discovered by
  scanning `datasets/{fisbe,synthetic,flylight}/<dataset>/{train,val,test}/*.zarr` (`services/sample_list.py`)
  at start and on the sidebar **Refresh** button — no per-dataset registration in the web code. The raw
  FlyLight stacks `downloads/**/*.h5j` show as dataset `h5j` (all channels, 12-bit, decoded on first open by
  `services/h5j_source.py`; needs PyAV in `webdev.ext3`), with a switch to their converted zarrs. Zarr
  access logic is in `web-viewer/server/services/zarr_reader.py`; BiaPy overlay loading in
  `services/biapy_loader.py`, on top of `services/biapy_results.py` (was `ipynb/scripts/biapy.py`).
- `web-viewer/client/` — Vite + React + TS. `npm install` then `npm run dev` (port 5173). The 3D viewer is
  `web-viewer/client/src/components/VolumeViewer3D.tsx`.

## Data

All data lives under `datasets/` (**gitignored** except the catalog `datasets/README.md`, which holds the
conventions and one table per dataset). Layout: `datasets/<category>/<name>/{train,val,test}/*.zarr`, category
`fisbe` (FISBe real + GT), `synthetic` (generated + GT) or `flylight` (FlyLight MCFO, no GT); rebuildable
tool-formatted copies (`nnUNet_*`, `nnssl_*`, `biapy-*`, `fg_points`) go in `datasets/derived/`. Dataset names are
unique across categories and code refers to them by bare name: in bash, `source sbatch/datasets.sh;
dataset_dir <name>`. A SquashFS-packed dataset keeps its parts in `<name>/sqf/` and lists them in
`<name>/source_sqf.txt`. Keep symlinks inside a dataset relative. Never recreate the old top-level `fisbe/`
dir (deleted 2026-12-03, see PatchPerPix above).

FISBe itself: download via the `nohup curl … zenodo …` recipe in `README.md`. Volumes are **Zarr, CZYX layout**,
split into `train/`/`val/`/`test/` under `datasets/fisbe/completely/` (and `datasets/fisbe/partly/`). PatchPerPix prep adds arrays
(`raw_normalized`, `gt_instances_rm_5`, `gt_numinst`, `gt_fg_rm_5`) into each `.zarr`.
The split manifest is `datasets/fisbe/sample_list_per_split.txt` (mirrored under
`evaluate-instance-segmentation/assets/`). A small committed sample lives at
`JRC_SS05008-20160318_24_B2_crop.zarr/`.

## Tests

`tests/` is the repo-level pytest suite, one subdir per component (`synthetic/`, `datasets/`,
`nnunet/`, `biapy/`, `nnssl/`, `ppp/`); `tests/README.md` covers layout, fixtures and markers (`gpu`, `data`, `slow`).
CPU tests run on the host: `/scratch/wmz2007/miniforge3/envs/basic/bin/python -m pytest` from the repo root.
For an overlay env or a GPU node, use `ENV=<overlay> TESTS=tests/<dir> sbatch sbatch/tests/pytest_sbatch.sh`.
The web server's tests live in its submodule: `python -m pytest web-viewer/tests` (all of them: `ENV=webdev TESTS=web-viewer/tests`).
When changing code a subdir covers, run that subdir; add tests there for new pure helpers.

## Conventions & gotchas

- **`PatchPerPix-novabro/experiments/ppp_experiments/`, `env/`, `datasets/` (except its README), `fisbe/`,
  `downloads/`, and `web-viewer` build/venv dirs are gitignored.** Don't add generated experiment output, overlays, or datasets to git.
- Long-running jobs are commonly launched with `nohup … > <name>.txt 2>&1 &` and their logs
  (`running.txt`, `nohup.out`, `evaluate.txt`, `job.txt`) tracked manually — these are scratch logs,
  not source.
- Notebooks in `ipynb/` are exploratory and grouped by topic (`eda/`, `biapy/`, `ppp/`, `hpc/`); the
  index with per-notebook status (runnable / partial / record-only) is `ipynb/README.md`. Reusable
  notebook code lives in `ipynb/view_augments/`. Each notebook's first cell finds the repo root and
  `chdir`s there, so data paths are repo-relative. Don't clear outputs of record-only notebooks (their inputs are archived).
- `CLAUDE_SETUP_GUIDE.md` documents the author's preferred Claude Code workflow (CLAUDE.md hierarchy,
  memory system, container-first rules) — a process doc, not part of the pipeline.
