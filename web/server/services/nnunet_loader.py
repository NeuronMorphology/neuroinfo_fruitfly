"""Load nnU-Net / nnssl-MAE instance predictions for the web viewer.

Instances come from ``nnunet_work_folder/decode_instances.py`` (region probabilities → instance labels) and
scores from ``score_fisbe.py`` (evalinstseg, same TOML shape as PatchPerPix / BiaPy). On-disk layout under
``NNUNET_RESULTS_BASE`` (default ``metrics/nnunet``)::

    <exp>/val_tune/<setting>/pred/<case>.zarr          volumes/pred_instance  uint32 (Z, Y, X)
    <exp>/val_tune/<setting>/eval_rm<rm>/<case>_volumes_pred_instance_cldice_greedy_rm<rm>.toml
    <exp>/test/<setting>/pred/...                       (same, frozen setting on the test split)
    <exp>/<dataset>/<setting>/pred/<case>.zarr          GT-less sets (e.g. himanshu_r044), no eval_rm*

One logical prediction set = ``(exp, setting)``: its ``val_tune``, ``test`` and ``<dataset>`` leaves are
merged, so the frozen setting overlays both FISBe splits (like PatchPerPix) and every extra dataset.
Set ids are ``nnunet:<exp>/<setting>``. A ``<dataset>`` leaf is a folder named like a dataset under
``datasets/`` (``sample_list.dataset_dir_names``). Its stems are namespaced ``<dataset>/<case>`` and match only
that dataset's samples (``himanshu`` and ``himanshu_r044`` share every case name); the FISBe leaves keep
bare stems.

To keep the dropdown short, each experiment lists only the settings that have a ``test`` or ``<dataset>``
leaf plus the best validation setting (top row of ``val_tune/ranking_rm<rm>.csv``); experiments without a
ranking file list every ``val_tune`` setting. ``NNUNET_SHOW_VAL_GRID=1`` lists every validation-grid setting.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from config import NNUNET_RESULTS_BASE, NNUNET_SHOW_VAL_GRID, NNUNET_WEB_RM
from services.local_stage import ensure_local
from services.sample_list import dataset_dir_names
from services.ttl_cache import ttl_cache
from services.volume_pipeline import (
    VolumeBytesResult,
    volume_array_to_bytes,
    zero_small_labels,
)
from services.zarr_store import open_array as open_cached_array

PREFIX = "nnunet:"
_PRED_KEY = "volumes/pred_instance"
_FISBE_LEAVES = ("val_tune", "test")  # FISBe completely split folders (bare stems)
_TOML_MARK = "_volumes_pred_instance"


def _dataset_leaves(exp_dir: Path) -> list[str]:
    """``<exp>/<dataset>/`` folders of GT-less sets (namespaced stems)."""
    names = dataset_dir_names()
    return sorted(
        p.name for p in exp_dir.iterdir()
        if p.is_dir() and p.name in names and p.name not in _FISBE_LEAVES
    )


def _leaves(exp_dir: Path) -> list[str]:
    """All leaf folders merged into one logical set, FISBe splits first."""
    return [*_FISBE_LEAVES, *_dataset_leaves(exp_dir)]


def _base() -> Path:
    return NNUNET_RESULTS_BASE.resolve()


def is_nnunet_set(set_id: str | None) -> bool:
    return bool(set_id) and set_id.startswith(PREFIX)


def _has_pred(pred_dir: Path) -> bool:
    return pred_dir.is_dir() and any(
        (p / "volumes" / "pred_instance" / ".zarray").is_file() for p in pred_dir.glob("*.zarr")
    )


def _best_val_setting(exp_dir: Path) -> str | None:
    """Top row (max mean S) of ``val_tune/ranking_rm<rm>.csv`` written by collect_scores.py."""
    path = exp_dir / "val_tune" / f"ranking_rm{NNUNET_WEB_RM}.csv"
    if not path.is_file():
        return None
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows[0]["name"] if rows else None


def _listed_settings(exp_dir: Path) -> list[str]:
    val = sorted(p.name for p in (exp_dir / "val_tune").glob("*") if _has_pred(p / "pred"))
    test = sorted(p.name for p in (exp_dir / "test").glob("*") if _has_pred(p / "pred"))
    extra = {
        p.name
        for ds in _dataset_leaves(exp_dir)
        for p in (exp_dir / ds).glob("*")
        if _has_pred(p / "pred")
    }
    if NNUNET_SHOW_VAL_GRID:
        return sorted(set(val) | set(test) | extra)
    best = _best_val_setting(exp_dir)
    if best is None:
        return sorted(set(val) | set(test) | extra)
    return sorted(set(test) | ({best} & set(val)) | extra)


@ttl_cache(60)
def discover_prediction_sets() -> list[dict]:
    """One set per listed ``(exp, setting)``; ``{"id","name","path","default","source","kind"}``."""
    base = _base()
    if not base.is_dir():
        return []
    sets: list[dict] = []
    for exp_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for setting in _listed_settings(exp_dir):
            leaves = [lf for lf in _leaves(exp_dir) if _has_pred(exp_dir / lf / setting / "pred")]
            if not leaves:
                continue
            splits = "+".join("val" if lf == "val_tune" else lf for lf in leaves)
            sets.append({
                "id": f"{PREFIX}{exp_dir.name}/{setting}",
                "name": f"{exp_dir.name} · {setting} ({splits})",
                "path": " | ".join(str(exp_dir / lf / setting) for lf in leaves),
                "default": False,
                "source": "nnunet",
                "kind": "instances",
            })
    return sets


def _leaf_dirs(set_id: str) -> list[Path]:
    """Setting dirs (``<exp>/<leaf>/<setting>``) that exist for a logical set id."""
    if not is_nnunet_set(set_id):
        raise ValueError(f"not an nnU-Net set: {set_id!r}")
    logical = set_id[len(PREFIX):]
    if logical.count("/") != 1 or ".." in logical:
        raise ValueError(f"bad nnU-Net set id: {set_id!r}")
    exp, setting = logical.split("/")
    exp_dir = _base() / exp
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"no nnU-Net outputs for {set_id!r}")
    dirs = [exp_dir / lf / setting for lf in _leaves(exp_dir)]
    dirs = [d for d in dirs if (d / "pred").is_dir()]
    if not dirs:
        raise FileNotFoundError(f"no nnU-Net outputs for {set_id!r}")
    return dirs


def _bare(stem: str) -> str:
    return stem.rsplit("/", 1)[-1]


def _is_dataset_leaf(leaf: Path) -> bool:
    """``<exp>/<dataset>/<setting>`` (namespaced stems) vs a FISBe ``val_tune`` / ``test`` leaf."""
    return leaf.parent.name not in _FISBE_LEAVES


def _zarr_for(leaf: Path, stem: str) -> Path:
    return leaf / "pred" / f"{_bare(stem)}.zarr"


def _leaf_for_stem(set_id: str, stem: str) -> Path | None:
    try:
        leaves = _leaf_dirs(set_id)
    except (FileNotFoundError, ValueError):
        return None
    if "/" in stem:
        # ``<dataset>/<case>``: a dataset leaf of that name only, else the FISBe leaves only, so a
        # himanshu stem never resolves to the himanshu_r044 leaf (same case names).
        dataset = stem.split("/", 1)[0]
        own = [lf for lf in leaves if _is_dataset_leaf(lf) and lf.parent.name == dataset]
        leaves = own or [lf for lf in leaves if not _is_dataset_leaf(lf)]
    for leaf in leaves:  # a FISBe sample is either val or test, never both
        if (_zarr_for(leaf, stem) / "volumes" / "pred_instance" / ".zarray").is_file():
            return leaf
    return None


def stems_for_set(set_id: str) -> set[str]:
    """Bare names for the FISBe leaves, ``<dataset>/<case>`` for dataset leaves."""
    try:
        leaves = _leaf_dirs(set_id)
    except (FileNotFoundError, ValueError):
        return set()
    stems: set[str] = set()
    for leaf in leaves:
        prefix = f"{leaf.parent.name}/" if _is_dataset_leaf(leaf) else ""
        for p in (leaf / "pred").glob("*.zarr"):
            if (p / "volumes" / "pred_instance" / ".zarray").is_file():
                stems.add(prefix + p.name[: -len(".zarr")])
    return stems


@ttl_cache(60)
def stems_with_predictions_any() -> set[str]:
    stems: set[str] = set()
    for s in discover_prediction_sets():
        stems |= stems_for_set(s["id"])
    return stems


def has_predicted_instances(stem: str, set_id: str | None = None) -> bool:
    return bool(set_id) and _leaf_for_stem(set_id, stem) is not None


def get_predicted_instances_meta(stem: str, set_id: str | None = None) -> dict | None:
    leaf = _leaf_for_stem(set_id, stem) if set_id else None
    if leaf is None:
        return None
    arr = open_cached_array(_zarr_for(leaf, stem), _PRED_KEY)
    return {"shape": [int(s) for s in arr.shape], "dtype": str(arr.dtype)}


def load_labels(stem: str, set_id: str) -> np.ndarray | None:
    """Full-resolution instance label volume (Z, Y, X) or None."""
    leaf = _leaf_for_stem(set_id, stem)
    if leaf is None:
        return None
    return np.asarray(open_cached_array(ensure_local(_zarr_for(leaf, stem)), _PRED_KEY)[:])


@lru_cache(maxsize=16)
def predicted_instances_to_bytes(
    stem: str,
    max_size: int,
    set_id: str | None = None,
    min_size: int = 0,
) -> VolumeBytesResult:
    """Load and downsample an nnU-Net instance overlay for 3D rendering."""
    if not set_id:
        raise ValueError("nnU-Net overlay requires a prediction_set id")
    volume = load_labels(stem, set_id)
    if volume is None:
        raise FileNotFoundError(f"No nnU-Net instances for {stem!r} in set {set_id!r}")
    volume = zero_small_labels(volume, min_size)
    return volume_array_to_bytes(volume, max_size=max_size, encoding="labels_rgb")


# --- metrics ---------------------------------------------------------------

def _eval_dir(leaf: Path) -> Path:
    return leaf / f"eval_rm{NNUNET_WEB_RM}"


def _toml_for(leaf: Path, stem: str) -> Path | None:
    d = _eval_dir(leaf)
    preferred = d / f"{_bare(stem)}{_TOML_MARK}_cldice_greedy_rm{NNUNET_WEB_RM}.toml"
    if preferred.is_file():
        return preferred
    matches = sorted(d.glob(f"{_bare(stem)}{_TOML_MARK}*.toml"))
    return matches[0] if matches else None


def _parse_toml(path: Path) -> dict:
    from services.ppp_metrics import _parse_instances_toml  # same evalinstseg TOML shape

    out = _parse_instances_toml(path)
    try:
        out["source"] = str(path.relative_to(_base()))
    except ValueError:
        out["source"] = str(path)
    return out


def get_sample_metrics(stem: str, set_id: str | None) -> dict:
    """``{toml, csv, leaderboard}`` for one sample, at rm ``NNUNET_WEB_RM``."""
    from services.fisbe_metrics import leaderboard_from_toml

    toml = None
    leaf = _leaf_for_stem(set_id, stem) if set_id else None
    if leaf is not None:
        path = _toml_for(leaf, stem)
        toml = _parse_toml(path) if path is not None else None
    return {"toml": toml, "csv": None, "leaderboard": leaderboard_from_toml(toml)}


def load_summary_table(set_id: str) -> dict[str, dict]:
    """Per-sample parsed TOMLs for the aggregate heatmap, keyed by bare sample name."""
    try:
        leaves = _leaf_dirs(set_id)
    except (FileNotFoundError, ValueError):
        return {}
    table: dict[str, dict] = {}
    for leaf in leaves:
        for path in sorted(_eval_dir(leaf).glob(f"*{_TOML_MARK}*.toml")):
            name = path.name[: path.name.find(_TOML_MARK)]
            table.setdefault(name, _parse_toml(path))
    return table
