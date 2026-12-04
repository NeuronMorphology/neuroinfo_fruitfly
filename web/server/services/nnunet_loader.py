"""Load nnU-Net / nnssl-MAE instance predictions (and GT oracles) for the web viewer.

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

GT oracles from ``nnunet_work_folder/gt_oracle.py`` live under ``ORACLE_RESULTS_BASE`` (default
``metrics/oracle``) with the same files but no experiment level and plain ``val`` / ``test`` leaves
(``{val,test}/<variant>/pred/<case>.zarr``). Their set ids are ``oracle:<variant>``; ``is_nnunet_set`` accepts
both prefixes, so every caller routes them here. Experiment folders named ``oracle*`` under
``NNUNET_RESULTS_BASE`` (the older val-only oracles) are tagged ``source: "oracle"`` too, and folders in
``NNUNET_HIDE_EXPS`` are not listed (their ids still resolve).

The viewer shows one row per results folder and a second list of that folder's settings, so each set carries
``folder`` (repo-relative), ``folder_name``, ``setting``, ``splits`` and ``best_val``. Each experiment lists
the settings that have a ``test`` or ``<dataset>`` leaf plus the best validation setting (top row of
``val_tune/ranking_rm<rm>.csv``); experiments without a ranking file list every ``val_tune`` setting.
``NNUNET_SHOW_VAL_GRID=1`` lists every validation-grid setting. Order: test-decoded settings, then
dataset-only ones, then validation-only ones, each alphabetical.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from config import (
    NNUNET_HIDE_EXPS,
    NNUNET_RESULTS_BASE,
    NNUNET_SHOW_VAL_GRID,
    NNUNET_WEB_RM,
    ORACLE_RESULTS_BASE,
    repo_rel,
)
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
ORACLE_PREFIX = "oracle:"
_PRED_KEY = "volumes/pred_instance"
# FISBe completely split folders (bare stems), (val, test): nnU-Net experiments vs metrics/oracle.
_NNUNET_LEAVES = ("val_tune", "test")
_ORACLE_LEAVES = ("val", "test")
_FISBE_LEAF_NAMES = frozenset(_NNUNET_LEAVES + _ORACLE_LEAVES)
_TOML_MARK = "_volumes_pred_instance"


def _dataset_leaves(exp_dir: Path) -> list[str]:
    """``<exp>/<dataset>/`` folders of GT-less sets (namespaced stems)."""
    names = dataset_dir_names()
    return sorted(
        p.name for p in exp_dir.iterdir()
        if p.is_dir() and p.name in names and p.name not in _FISBE_LEAF_NAMES
    )


def _leaves(exp_dir: Path, fisbe_leaves: tuple[str, str]) -> list[str]:
    """All leaf folders merged into one logical set, FISBe splits first."""
    return [*fisbe_leaves, *_dataset_leaves(exp_dir)]


def _base() -> Path:
    return NNUNET_RESULTS_BASE.resolve()


def _oracle_base() -> Path:
    return ORACLE_RESULTS_BASE.resolve()


def is_nnunet_set(set_id: str | None) -> bool:
    """True for ids this module serves: ``nnunet:<exp>/<setting>`` and ``oracle:<variant>``."""
    return bool(set_id) and set_id.startswith((PREFIX, ORACLE_PREFIX))


def _has_pred(pred_dir: Path) -> bool:
    return pred_dir.is_dir() and any(
        (p / "volumes" / "pred_instance" / ".zarray").is_file() for p in pred_dir.glob("*.zarr")
    )


def _best_val_setting(exp_dir: Path, val_leaf: str) -> str | None:
    """Top row (max mean S) of ``<val_leaf>/ranking_rm<rm>.csv`` written by collect_scores.py."""
    path = exp_dir / val_leaf / f"ranking_rm{NNUNET_WEB_RM}.csv"
    if not path.is_file():
        return None
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows[0]["name"] if rows else None


def _listed_settings(exp_dir: Path, fisbe_leaves: tuple[str, str], best: str | None) -> list[str]:
    """Settings to list: test-decoded, then dataset-only, then validation-only (each sorted)."""
    val_leaf, test_leaf = fisbe_leaves
    val = {p.name for p in (exp_dir / val_leaf).glob("*") if _has_pred(p / "pred")}
    test = {p.name for p in (exp_dir / test_leaf).glob("*") if _has_pred(p / "pred")}
    extra = {
        p.name
        for ds in _dataset_leaves(exp_dir)
        for p in (exp_dir / ds).glob("*")
        if _has_pred(p / "pred")
    }
    if NNUNET_SHOW_VAL_GRID or best is None:
        val_listed = val
    else:
        val_listed = {best} & val
    return [*sorted(test), *sorted(extra - test), *sorted(val_listed - test - extra)]


def _folder_sets(
    exp_dir: Path,
    fisbe_leaves: tuple[str, str],
    *,
    id_prefix: str,
    source: str,
    folder_name: str,
) -> list[dict]:
    """One set per listed setting of one results folder."""
    best = _best_val_setting(exp_dir, fisbe_leaves[0])
    sets: list[dict] = []
    for setting in _listed_settings(exp_dir, fisbe_leaves, best):
        leaves = [
            lf for lf in _leaves(exp_dir, fisbe_leaves) if _has_pred(exp_dir / lf / setting / "pred")
        ]
        if not leaves:
            continue
        splits = ["val" if lf == fisbe_leaves[0] else lf for lf in leaves]
        sets.append({
            "id": f"{id_prefix}{setting}",
            "name": f"{folder_name} · {setting} ({'+'.join(splits)})",
            "path": " | ".join(str(exp_dir / lf / setting) for lf in leaves),
            "default": False,
            "source": source,
            "kind": "instances",
            "folder": repo_rel(exp_dir),
            "folder_name": folder_name,
            "setting": setting,
            "splits": splits,
            "best_val": setting == best,
        })
    return sets


@ttl_cache(60)
def discover_prediction_sets() -> list[dict]:
    """nnU-Net experiment sets, then ``metrics/oracle`` variants.

    Each entry: ``{"id","name","path","default","source","kind","folder","folder_name","setting",
    "splits","best_val"}``; ``source`` is ``"nnunet"`` or ``"oracle"``.
    """
    sets: list[dict] = []
    base = _base()
    if base.is_dir():
        for exp_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            exp = exp_dir.name
            if exp in NNUNET_HIDE_EXPS:
                continue
            oracle = exp.startswith("oracle")
            sets += _folder_sets(
                exp_dir,
                _NNUNET_LEAVES,
                id_prefix=f"{PREFIX}{exp}/",
                source="oracle" if oracle else "nnunet",
                folder_name=f"nnunet/{exp}" if oracle else exp,
            )
    obase = _oracle_base()
    if obase.is_dir():
        sets += _folder_sets(
            obase, _ORACLE_LEAVES, id_prefix=ORACLE_PREFIX, source="oracle", folder_name=obase.name
        )
    return sets


def _resolve(set_id: str) -> tuple[Path, str, tuple[str, str]]:
    """``(folder, setting, fisbe_leaves)`` for a set id; ``ValueError`` on a malformed id."""
    if not is_nnunet_set(set_id):
        raise ValueError(f"not an nnU-Net set: {set_id!r}")
    if set_id.startswith(ORACLE_PREFIX):
        setting = set_id[len(ORACLE_PREFIX):]
        if not setting or "/" in setting or ".." in setting:
            raise ValueError(f"bad oracle set id: {set_id!r}")
        return _oracle_base(), setting, _ORACLE_LEAVES
    logical = set_id[len(PREFIX):]
    if logical.count("/") != 1 or ".." in logical:
        raise ValueError(f"bad nnU-Net set id: {set_id!r}")
    exp, setting = logical.split("/")
    if not exp or not setting:
        raise ValueError(f"bad nnU-Net set id: {set_id!r}")
    return _base() / exp, setting, _NNUNET_LEAVES


def _leaf_dirs(set_id: str) -> list[Path]:
    """Setting dirs (``<folder>/<leaf>/<setting>``) that exist for a logical set id."""
    exp_dir, setting, fisbe_leaves = _resolve(set_id)
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"no nnU-Net outputs for {set_id!r}")
    dirs = [exp_dir / lf / setting for lf in _leaves(exp_dir, fisbe_leaves)]
    dirs = [d for d in dirs if (d / "pred").is_dir()]
    if not dirs:
        raise FileNotFoundError(f"no nnU-Net outputs for {set_id!r}")
    return dirs


def _bare(stem: str) -> str:
    return stem.rsplit("/", 1)[-1]


def _is_dataset_leaf(leaf: Path) -> bool:
    """``<exp>/<dataset>/<setting>`` (namespaced stems) vs a FISBe ``val_tune`` / ``val`` / ``test`` leaf."""
    return leaf.parent.name not in _FISBE_LEAF_NAMES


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
    out["source"] = str(path)
    for root in (_base(), _oracle_base().parent):  # oracle TOMLs read as oracle/<split>/...
        try:
            out["source"] = str(path.resolve().relative_to(root))
            break
        except ValueError:
            continue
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
