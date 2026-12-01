"""Shared fixtures and marker handling for the repo-level test suite (see tests/README.md).

Fixtures:
  repo_root        Path of the repo root.
  load_script      import a non-package script (nnunet_work_folder/*.py, sbatch/ppp/*.py, ...) by path.
  datasets_tree    build a tmp ``<root>/<rel>/<sample>.zarr/`` tree from a dict.
  tiny_fisbe_zarr  write a small FISBe-style zarr v2 (volumes/raw, gt_instances, gt_numinst).

Markers (registered in pytest.ini):
  gpu   skipped unless torch sees a CUDA device (torch is imported only if a gpu test was collected).
  data  skipped when none of datasets/{fisbe,synthetic,flylight} exist.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CATEGORIES = ("fisbe", "synthetic", "flylight")


def _gpu_unavailable() -> str | None:
    """Reason to skip gpu tests, or None when a CUDA device is usable."""
    try:
        import torch
    except ImportError:
        return "torch is not installed in this env"
    if not torch.cuda.is_available():
        return "no CUDA device visible (run on a GPU node with singularity --nv)"
    return None


def pytest_collection_modifyitems(config, items):
    gpu_items = [it for it in items if it.get_closest_marker("gpu")]
    if gpu_items:
        reason = _gpu_unavailable()
        if reason:
            for it in gpu_items:
                it.add_marker(pytest.mark.skip(reason=reason))
    data_items = [it for it in items if it.get_closest_marker("data")]
    if data_items and not any((REPO_ROOT / "datasets" / c).is_dir() for c in DATA_CATEGORIES):
        for it in data_items:
            it.add_marker(pytest.mark.skip(reason="no datasets/{fisbe,synthetic,flylight} here"))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def load_script(monkeypatch):
    """Return ``load(relpath, extra_paths=())`` that imports a repo script by file path.

    The script's own directory (and each of ``extra_paths``, repo-relative) is prepended to
    sys.path for the test, so sibling imports (ppp_datasets -> needs_decode -> ppp_config_path)
    resolve. The module is registered in sys.modules under ``script__<relpath>`` for the test only.
    """

    def load(relpath: str, extra_paths=()):
        path = REPO_ROOT / relpath
        if not path.is_file():
            raise FileNotFoundError(path)
        for p in (*[REPO_ROOT / e for e in extra_paths], path.parent):
            monkeypatch.syspath_prepend(str(p))
        name = "script__" + re.sub(r"\W", "_", relpath[:-3] if relpath.endswith(".py") else relpath)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def datasets_tree(tmp_path):
    """Return ``make(spec, root=None)`` building empty zarr dirs.

    spec maps a root-relative dir to sample names, e.g.
    ``{"fisbe/completely/train": ["a", "b"], "synthetic/x/test": ["c.zarr.partial"]}``.
    A name without a dot gets ``.zarr`` appended; a name with a dot is used as is. Each sample dir
    gets a zarr v2 ``.zgroup``. A spec value of ``[]`` just creates the dir. Returns the root
    (default ``<tmp_path>/datasets``).
    """

    def make(spec: dict, root=None) -> Path:
        root = Path(root) if root is not None else tmp_path / "datasets"
        for rel, samples in spec.items():
            d = root / rel
            d.mkdir(parents=True, exist_ok=True)
            for s in samples:
                z = d / (s if "." in s else f"{s}.zarr")
                z.mkdir(parents=True, exist_ok=True)
                (z / ".zgroup").write_text('{"zarr_format": 2}\n')
        return root

    return make


def _zarr_major() -> int:
    import zarr

    return int(zarr.__version__.split(".")[0])


def _write_array(group, name, data):
    if _zarr_major() >= 3:
        group.create_array(name, data=data, chunks=data.shape)
    else:
        group.create_dataset(name, data=data, chunks=data.shape)


def tiny_gt(shape=(6, 12, 16)):
    """GT instances [4, Z, Y, X] uint8: A and B touch, C overlaps B, D is isolated."""
    import numpy as np

    gt = np.zeros((4, *shape), np.uint8)
    gt[0, 2:4, 2, 1:6] = 1      # A
    gt[1, 2:4, 3, 1:14] = 1     # B: next row to A (contact), longer
    gt[2, 2:4, 3, 11:14] = 1    # C: same voxels as the end of B (overlap)
    gt[3, 2:4, 9, 2:12] = 1     # D: isolated
    return gt


@pytest.fixture
def tiny_fisbe_zarr():
    """Return ``make(path, shape=(6, 12, 16), seed=0) -> path`` writing a FISBe-style zarr v2 group.

    volumes/raw [3,Z,Y,X] uint16 (random), volumes/gt_instances [4,Z,Y,X] uint8 (``tiny_gt``),
    volumes/gt_numinst [Z,Y,X] uint8 = number of instances per voxel.
    """
    np = pytest.importorskip("numpy")
    zarr = pytest.importorskip("zarr")

    def make(path, shape=(6, 12, 16), seed=0) -> Path:
        path = Path(path)
        rng = np.random.default_rng(seed)
        raw = rng.integers(0, 4096, size=(3, *shape), dtype=np.uint16)
        gt = tiny_gt(shape)
        kw = {"zarr_format": 2} if _zarr_major() >= 3 else {}
        root = zarr.open_group(str(path), mode="w", **kw)
        vol = root.create_group("volumes")
        _write_array(vol, "raw", raw)
        _write_array(vol, "gt_instances", gt)
        _write_array(vol, "gt_numinst", gt.sum(0).astype(np.uint8))
        return path

    return make
