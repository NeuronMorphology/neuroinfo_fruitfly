"""server/ imports its modules top-level (``config``, ``services.*``), as uvicorn runs it from server/."""
import sys
from pathlib import Path

import pytest

WEB_SERVER = Path(__file__).resolve().parents[1] / "server"
if str(WEB_SERVER) not in sys.path:
    sys.path.insert(0, str(WEB_SERVER))


@pytest.fixture
def sample_list(monkeypatch):
    """Return ``use(datasets_root, legacy_list=None, h5j_root=None)`` pointing services.sample_list at a tmp tree.

    Patches the module's DATASETS_ROOT / FISBE_ROOT (= <root>/fisbe/completely) / SAMPLE_LIST_PATH /
    H5J_ROOT (default ``<root>/no_h5j``, so the real downloads/ is never scanned) and drops its cached
    scan, so each test starts from a fresh scan. Returns the module.
    """
    from services import sample_list as sl

    def use(datasets_root, legacy_list=None, h5j_root=None):
        root = Path(datasets_root).resolve()
        monkeypatch.setattr(sl, "DATASETS_ROOT", root)
        monkeypatch.setattr(sl, "FISBE_ROOT", root / "fisbe" / "completely")
        monkeypatch.setattr(sl, "SAMPLE_LIST_PATH",
                            Path(legacy_list) if legacy_list else root / "no_legacy_list.txt")
        monkeypatch.setattr(sl, "H5J_ROOT",
                            Path(h5j_root).resolve() if h5j_root else root / "no_h5j")
        monkeypatch.setattr(sl, "_scan", None)
        return sl

    return use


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


def pytest_collection_modifyitems(items):
    """Skip ``data`` tests when the parent checkout has no datasets/."""
    from config import DATASET_CATEGORIES, DATASETS_ROOT

    if any((DATASETS_ROOT / c).is_dir() for c in DATASET_CATEGORIES):
        return
    for item in items:
        if item.get_closest_marker("data"):
            item.add_marker(pytest.mark.skip(reason=f"no datasets under {DATASETS_ROOT}"))
