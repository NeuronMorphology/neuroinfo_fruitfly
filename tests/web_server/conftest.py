"""web/server imports its modules top-level (``config``, ``services.*``), as uvicorn runs it from web/server."""
import sys
from pathlib import Path

import pytest

WEB_SERVER = Path(__file__).resolve().parents[2] / "web" / "server"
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
