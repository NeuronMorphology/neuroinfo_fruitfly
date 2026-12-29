"""Synthetic tab without the generator: a clear error instead of an import crash."""
import sys
from pathlib import Path

import pytest


def test_missing_generator_is_reported(tmp_path, monkeypatch):
    from services import synth_preview as sp

    monkeypatch.setattr(sp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not (Path(p) / "synthetic").is_dir()])
    for name in [m for m in sys.modules if m.split(".")[0] == "synthetic"]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(sp.GeneratorMissing, match="FISBE_REPO_ROOT"):
        sp.schema()
