"""Server configuration via environment variables."""

from __future__ import annotations

import os
from pathlib import Path

_SERVER_DIR = Path(__file__).resolve().parent
# The neuroinfo_fruitfly checkout holding datasets/, metrics/, downloads/ and synthetic/. Default: the folder
# this repo is checked out in (it is the ``web/`` submodule there). Set FISBE_REPO_ROOT when it lives elsewhere.
_REPO_ROOT = Path(os.environ.get("FISBE_REPO_ROOT") or _SERVER_DIR.parent.parent).resolve()

REPO_ROOT = _REPO_ROOT

# All datasets live at <DATASETS_ROOT>/<category>/<name>/{train,val,test}/*.zarr (datasets/README.md).
# Only the source categories below are scanned for samples; datasets/derived/ (nnU-Net, nnssl, BiaPy
# copies) is not. Dataset names are unique across categories.
DATASETS_ROOT = Path(
    os.environ.get("DATASETS_ROOT", _REPO_ROOT / "datasets")
).resolve()
DATASET_CATEGORIES = ("fisbe", "synthetic", "flylight")

FISBE_ROOT = Path(
    os.environ.get("FISBE_ROOT", DATASETS_ROOT / "fisbe" / "completely")
).resolve()

# Pre-generated maximum-intensity-projection PNGs shipped with FISBe
# (fisbe_v1.0_mips.zip). Each PNG is a side-by-side composite: left half is the
# original colored raw MIP, right half is the GT instance-segmentation MIP.
# Layout: <mips>/<dataset>/<split>/<name>.png (dataset = completely|partly).
FISBE_MIPS_ROOT = Path(
    os.environ.get("FISBE_MIPS_ROOT", FISBE_ROOT.parent / "mips")
).resolve()

# Samples are discovered by scanning DATASETS_ROOT (services/sample_list.py). This legacy
# list is only a split record for datasets whose volumes are gone, so their old metrics still
# group by split × dataset in the Aggregate / Instance sizes tabs. It never feeds the sidebar.
SAMPLE_LIST_PATH = Path(
    os.environ.get(
        "SAMPLE_LIST_PATH",
        _REPO_ROOT
        / "evaluate-instance-segmentation"
        / "assets"
        / "sample_list_per_split.txt",
    )
).resolve()

# Base dir scanned for PatchPerPix prediction sets. Each experiment under this
# base can expose two kinds of overlay: the per-voxel count map
# (``{test,val}/processed/<ckpt>/<stem>.zarr`` → ``volumes/pred_numinst``) and
# the final vote-instances labels
# (``{test,val}/instanced/.../<stem>.hdf`` → dataset ``vote_instances``).
# Matching val/test leaves are merged into one logical set (see ppp_loader).
# Jobs write here via ``--root ../../metrics/ppp``. See ``services/ppp_loader.py``.
PPP_EXPERIMENTS_BASE = Path(
    os.environ.get(
        "PPP_EXPERIMENTS_BASE",
        _REPO_ROOT / "metrics" / "ppp",
    )
).resolve()

# Base dir scanned for nnU-Net / nnssl-MAE instance predictions
# (``<exp>/{val_tune,test}/<setting>/pred/<case>.zarr`` → ``volumes/pred_instance``, scores in
# ``eval_rm<rm>/``). See ``services/nnunet_loader.py``.
NNUNET_RESULTS_BASE = Path(
    os.environ.get("NNUNET_RESULTS_BASE", _REPO_ROOT / "metrics" / "nnunet")
).resolve()
# Which rm (min GT size) score files the metrics panel / heatmap read.
NNUNET_WEB_RM = int(os.environ.get("NNUNET_WEB_RM", "1500"))
# 1 = list every val-grid setting; default lists test settings + the best val setting per experiment.
NNUNET_SHOW_VAL_GRID = os.environ.get("NNUNET_SHOW_VAL_GRID", "0").strip().lower() in ("1", "true", "yes")
# Experiment folders under NNUNET_RESULTS_BASE never listed (comma-separated). Default: the
# 2026-11-20 val-only oracles that metrics/oracle reproduces (oracle_r3 stays: only radius-3 copy).
NNUNET_HIDE_EXPS = frozenset(
    s.strip()
    for s in os.environ.get("NNUNET_HIDE_EXPS", "oracle,oracle_r2").split(",")
    if s.strip()
)

# GT oracles from nnunet_work_folder/gt_oracle.py: ``{val,test}/<variant>/pred/<case>.zarr``
# (same files as an nnU-Net setting, no experiment level). Set ids ``oracle:<variant>``.
ORACLE_RESULTS_BASE = Path(
    os.environ.get("ORACLE_RESULTS_BASE", _REPO_ROOT / "metrics" / "oracle")
).resolve()


def repo_rel(path: Path | str) -> str:
    """``path`` relative to the repo root, or the absolute path when it lies outside."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(_REPO_ROOT.resolve()))
    except ValueError:
        return str(p)

# Process-wide Zarr chunk cache (zarr.experimental.CacheStore). Soft budget in
# bytes for decompressed chunks kept in RAM so concurrent raw/gt/RGB reads
# reuse Blosc-decoded data. Default 2 GiB.
WEB_ZARR_CACHE_BYTES = int(
    os.environ.get("WEB_ZARR_CACHE_BYTES", str(2_000_000_000))
)

# Lazy copy-on-first-open destination for FISBe zarrs and prediction inputs.
# When unset: use $SLURM_TMPDIR/fisbe_web_stage if SLURM_TMPDIR is set, else
# disable staging (return source paths unchanged — safe for local dev).
# Set WEB_STAGE_DIR="" explicitly to force-disable even under SLURM.
def _default_stage_dir() -> Path | None:
    if "WEB_STAGE_DIR" in os.environ:
        raw = os.environ["WEB_STAGE_DIR"].strip()
        return Path(raw).resolve() if raw else None
    slurm_tmp = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm_tmp:
        return Path(slurm_tmp).resolve() / "fisbe_web_stage"
    return None


WEB_STAGE_DIR = _default_stage_dir()

# Synthetic tab (services/synth_preview.py): samples generated from the knobs are written as
# zarrs here and served as dataset ``synth_preview`` (never listed in the sidebar). Default:
# $SLURM_TMPDIR/synth_preview under SLURM, else web/.synth_preview. Only the newest
# SYNTH_PREVIEW_KEEP previews stay on disk.
SYNTH_PREVIEW_DATASET = "synth_preview"


def _default_synth_preview_dir() -> Path:
    raw = os.environ.get("SYNTH_PREVIEW_DIR", "").strip()
    if raw:
        return Path(raw).resolve()
    slurm_tmp = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm_tmp:
        return Path(slurm_tmp).resolve() / "synth_preview"
    return _SERVER_DIR.parent / ".synth_preview"


SYNTH_PREVIEW_DIR = _default_synth_preview_dir()

# Raw FlyLight stacks (services/h5j_source.py): every ``H5J_ROOT/**/*.h5j`` (the flylight-mcfo download
# cache, ``downloads/<release>/<line>/<stack>.h5j``) is listed as a sample of dataset ``h5j``, split
# ``test``, named like its converted zarr. On first open a stack is decoded, all channels and 12-bit values
# kept, into a cache zarr under H5J_CACHE_DIR ($SLURM_TMPDIR/h5j_cache under SLURM, else web/.h5j_cache);
# only the H5J_CACHE_KEEP most recently opened stay on disk.
H5J_DATASET = "h5j"
H5J_ROOT = Path(os.environ.get("H5J_ROOT", _REPO_ROOT / "downloads")).resolve()


def _default_h5j_cache_dir() -> Path:
    raw = os.environ.get("H5J_CACHE_DIR", "").strip()
    if raw:
        return Path(raw).resolve()
    slurm_tmp = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm_tmp:
        return Path(slurm_tmp).resolve() / "h5j_cache"
    return _SERVER_DIR.parent / ".h5j_cache"


H5J_CACHE_DIR = _default_h5j_cache_dir()
H5J_CACHE_KEEP = max(1, int(os.environ.get("H5J_CACHE_KEEP", "12")))
SYNTH_PREVIEW_KEEP = max(1, int(os.environ.get("SYNTH_PREVIEW_KEEP", "5")))
# Presets saved from the Synthetic tab; `generate.py render --params-json <file>` reads them.
SYNTH_PRESET_DIR = Path(
    os.environ.get(
        "SYNTH_PRESET_DIR", _REPO_ROOT / "synthetic" / "simple_tubes" / "presets"
    )
).resolve()

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
