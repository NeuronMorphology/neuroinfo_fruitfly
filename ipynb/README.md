# ipynb/ — exploratory notebooks

Notebooks are grouped by topic. **Status** says whether a notebook can still run against what is on disk:

- **runnable**: all inputs exist.
- **partial**: some sections run, others point at data that is gone.
- **record-only**: inputs were deleted or archived, so the saved outputs are the record. Don't clear their outputs.

## `eda/` — FISBe and dataset exploration

| Notebook | What it does | Inputs | Status |
|---|---|---|---|
| `fisbe_eda.ipynb` | Opens FISBe `completely` volumes, builds the tiff copy for BiaPy, views PPP and BiaPy results | `datasets/fisbe/completely/`, PPP `ppp_experiments/`, `biapy_work_folder/results/`, `fisbe/biapy/` | partial. The `completely` section runs; the PPP/BiaPy result sections and `raw_normalized` are gone. ⚠ the tiff cell runs `shutil.rmtree("fisbe/biapy")` |
| `split_eda.ipynb` | Split-GAL4 screen lines vs eLife cell-type table, MCFO line lists | `data_download_methods/cell_split/*.csv` | runnable |
| `flylight-eda.ipynb` | Browse the eLife 98405 cell-type lines table (load, value counts, lookup/filter) | `data_download_methods/cell_split/elife-98405-fig1-data1-v2.xlsx - Cell type lines.csv` | runnable |
| `h5j_specs.ipynb` | Bit depth, value range, dimensions and voxel size of the downloaded FlyLight `.h5j` stacks (one walkthrough + a table of all) | `downloads/**/*.h5j`; needs PyAV (`av`) in the `basic` kernel | runnable |
| `eda_images.ipynb` | Raw/skeleton image viewing and skeletonization animation (PyImageJ) | hard-coded laptop `PROJECT_DIR`, `skeletons/` | record-only |
| `gt_connectivity.ipynb` | 26-connected component check per `gt_instances` channel | `imaging_helpers_hpc/output/gt_instance_connectivity.csv` | runnable |

## `biapy/` — BiaPy augmentation, results and metrics (Aug–Oct 2026)

Record-only. The old `metrics/biapy/*` runs are only in `/archive` (`metrics-biapy.zip`). The `fisbe/biapy-*` variants, `metrics/vesselfm` and most `sbatch/biapy/*.out` logs are gone.

| Notebook | What it does |
|---|---|
| `01_base_images.ipynb` | Base FISBe images: MIPs, per-channel stats and distributions |
| `02_augmentations.ipynb` | Channel-rot / channel-scale / instance-scale augmentations (TIFF and Zarr) and BiaPy aug dumps |
| `03_results_noaug.ipynb` | Predictions and GT channels for the no-aug runs (v1–v4, seunet/unetr) |
| `04_gt_channels.ipynb` | GT label channels (F, Dc, Dn, P, …) with extra options, skeleton GT review |
| `05_pred_channels.ipynb` | Raw prediction channels thresholded like the watershed seed/growth masks |
| `06_seg_watershed.ipynb` | Instance predictions vs GT, VesselFM comparison |
| `07_instance_merging.ipynb` | Instance-merging research and algorithm |
| `metrics_compile.ipynb` | Rolls up `test_results_metrics.csv` across configs × jobs |
| `eval_inst_metrics.ipynb` | Rolls up eval-inst TOML metrics per sample |
| `biapy_training_log_tracker.ipynb` | Parses partitioned SLURM train `.out` logs (`biapy_work_folder/biapy_train_track.py`) |
| `fdb_winner_metric_summary.ipynb` | RayTune FDb short-winner comparison: Dice vs Skeleton |

## `ppp/` — PatchPerPix

| Notebook | What it does | Inputs | Status |
|---|---|---|---|
| `ppp_training_log_tracker.ipynb` | Train/val loss curves from `run.log` (`PatchPerPix-novabro/experiments/ppp_train_track.py`) | `metrics/ppp/<exp>/run.log` (moved to `/archive/wmz2007/ppp/`) | record-only |

## `hpc/`

| Notebook | What it does | Inputs | Status |
|---|---|---|---|
| `gpu_util.ipynb` | Reads an `nvidia-smi` GPU-utilization CSV logged by an sbatch job | `gpu_log/<project>/gpu_usage_log_*.csv` (the PPP logs are gone; point it at a current log) | record-only |

## Other folders

- `view_augments/`: **notebook helper package** (MIPs, augmentation plots, metric/prediction review). Import it after the root cell with `from view_augments.metric_review import ...`. `export_biapy_mip_review.py` is also a CLI.
- `scripts/biapy.py`: BiaPy result discovery and loading, **used by the web server** (`web/server/services/biapy_loader.py`). No notebook imports it. Moving or renaming it breaks the viewer.
- `_archive/`: Aug 14 HTML exports of early augmentation/training-tracker notebooks, plus the original `augmentation.ipynb`.

## Conventions

- **First cell**: resolve the repo root and `chdir` to it, so every data path is repo-relative. This works whether the kernel starts in `ipynb/<topic>/` or at the repo root:
  ```python
  import os, sys
  from pathlib import Path

  root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "ipynb").is_dir())
  os.chdir(root)
  sys.path.insert(0, str(root / "ipynb"))  # only if you import view_augments
  ```
- Put reusable code in `view_augments/`, not in notebook cells.
- Keep big image and animation outputs out of active notebooks before committing. Record-only notebooks are the exception, since their outputs are the record.
- New notebooks go in a topic folder (`eda/`, `biapy/`, `ppp/`, `hpc/`, or a new one), never at the repo root or loose in `ipynb/`.
