"""web/server prediction-set discovery for the two-level picker (folder → decode setting).

nnunet_loader serves nnU-Net experiments (``nnunet:<exp>/<setting>``) and GT oracles
(``oracle:<variant>`` under metrics/oracle). Needs zarr 3 (``zarr.experimental``): the ``webdev`` overlay.
"""
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("zarr.experimental.cache_store")

RM = 1500


def _pred(leaf: Path, *cases: str) -> None:
    """Write empty ``<leaf>/pred/<case>.zarr/volumes/pred_instance/.zarray`` markers."""
    for case in cases:
        arr = leaf / "pred" / f"{case}.zarr" / "volumes" / "pred_instance"
        arr.mkdir(parents=True)
        (arr / ".zarray").write_text("{}")


def _ranking(split_dir: Path, *names: str) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{n},0.5\n" for n in names)
    (split_dir / f"ranking_rm{RM}.csv").write_text("name,S_mean\n" + rows)


@pytest.fixture
def loader(monkeypatch, tmp_path):
    """nnunet_loader pointed at tmp nnU-Net / oracle trees; returns ``(module, nnunet_base, oracle_base)``."""
    from services import nnunet_loader as nl

    nn = tmp_path / "metrics" / "nnunet"
    a = nn / "expA"
    for s in ("s_cc", "s_ct", "s_best", "s_other"):
        _pred(a / "val_tune" / s, "v1")
    _ranking(a / "val_tune", "s_best", "s_other")
    _pred(a / "test" / "s_ct", "t1")
    _pred(a / "test" / "s_cc", "t1")
    (a / "test" / "nnunet_out_final").mkdir()             # raw nnU-Net output: no pred/, never listed
    _pred(a / "himanshu_20x_2k" / "s_cc", "h1")
    _pred(a / "himanshu_20x_2k" / "s_ds", "h1")            # dataset-only setting
    for s in ("x", "y"):                                    # no ranking file: whole val grid listed
        _pred(nn / "expB" / "val_tune" / s, "v1")
    _pred(nn / "oracle" / "val_tune" / "oracle_contact", "v1")      # hidden
    _pred(nn / "oracle_r3" / "val_tune" / "oracle_contact", "v1")   # listed as an oracle
    _ranking(nn / "oracle_r3" / "val_tune", "oracle_contact")
    (nn / "nnUNet_results" / "Dataset501_FISBeCompletely").mkdir(parents=True)

    orc = tmp_path / "metrics" / "oracle"
    for v in ("flat", "r1_cc"):
        _pred(orc / "val" / v, "v1")
        _pred(orc / "test" / v, "t1")
    (orc / "val" / "gt" / f"eval_rm{RM}").mkdir(parents=True)  # scored straight from GT: no pred/
    _ranking(orc / "val", "gt", "flat", "r1_cc")

    monkeypatch.setattr(nl, "NNUNET_RESULTS_BASE", nn)
    monkeypatch.setattr(nl, "ORACLE_RESULTS_BASE", orc)
    monkeypatch.setattr(nl, "NNUNET_HIDE_EXPS", frozenset({"oracle"}))
    monkeypatch.setattr(nl, "NNUNET_SHOW_VAL_GRID", False)
    monkeypatch.setattr(nl, "NNUNET_WEB_RM", RM)
    monkeypatch.setattr(nl, "dataset_dir_names", lambda: frozenset({"himanshu_20x_2k"}))
    nl.discover_prediction_sets.cache_clear()
    yield nl, nn, orc
    nl.discover_prediction_sets.cache_clear()


def _by_id(sets):
    return {s["id"]: s for s in sets}


def test_nnunet_settings_order_and_fields(loader):
    nl, nn, _ = loader
    sets = [s for s in nl.discover_prediction_sets() if s.get("folder_name") == "expA"]
    # test-decoded first, then dataset-only, then the best val setting; s_other (val only) not listed
    assert [s["setting"] for s in sets] == ["s_cc", "s_ct", "s_ds", "s_best"]
    got = _by_id(sets)
    cc = got["nnunet:expA/s_cc"]
    assert cc["splits"] == ["val", "test", "himanshu_20x_2k"]
    assert cc["source"] == "nnunet" and cc["kind"] == "instances"
    assert cc["folder"] == str((nn / "expA").resolve())  # outside the repo → absolute path
    assert cc["best_val"] is False
    assert got["nnunet:expA/s_ds"]["splits"] == ["himanshu_20x_2k"]
    assert got["nnunet:expA/s_best"]["splits"] == ["val"]
    assert got["nnunet:expA/s_best"]["best_val"] is True
    assert cc["name"] == "expA · s_cc (val+test+himanshu_20x_2k)"


def test_no_ranking_lists_whole_val_grid(loader):
    nl, _, _ = loader
    sets = [s for s in nl.discover_prediction_sets() if s.get("folder_name") == "expB"]
    assert [s["setting"] for s in sets] == ["x", "y"]


def test_hidden_and_oracle_folders(loader):
    nl, _, _ = loader
    sets = nl.discover_prediction_sets()
    names = {s["folder_name"] for s in sets}
    assert "oracle" in names                    # metrics/oracle
    assert "nnunet/oracle" not in names         # hidden by NNUNET_HIDE_EXPS
    assert not any(n.startswith("nnUNet_results") for n in names)
    r3 = _by_id(sets)["nnunet:oracle_r3/oracle_contact"]
    assert r3["source"] == "oracle" and r3["folder_name"] == "nnunet/oracle_r3"
    assert r3["splits"] == ["val"] and r3["best_val"] is True


def test_metrics_oracle_variants(loader):
    nl, _, orc = loader
    sets = [s for s in nl.discover_prediction_sets() if s["id"].startswith(nl.ORACLE_PREFIX)]
    # gt tops the ranking but has no pred/, so it is not listed and nothing is "best val"
    assert [s["id"] for s in sets] == ["oracle:flat", "oracle:r1_cc"]
    assert all(s["source"] == "oracle" and s["splits"] == ["val", "test"] for s in sets)
    assert not any(s["best_val"] for s in sets)
    assert nl.is_nnunet_set("oracle:r1_cc")
    orc = orc.resolve()
    assert nl._leaf_dirs("oracle:r1_cc") == [orc / "val" / "r1_cc", orc / "test" / "r1_cc"]
    assert nl.stems_for_set("oracle:r1_cc") == {"v1", "t1"}
    assert nl.has_predicted_instances("t1", "oracle:r1_cc")


def test_nnunet_stems_and_dataset_leaf(loader):
    nl, _, _ = loader
    assert nl.stems_for_set("nnunet:expA/s_cc") == {"v1", "t1", "himanshu_20x_2k/h1"}
    assert nl.has_predicted_instances("himanshu_20x_2k/h1", "nnunet:expA/s_cc")
    # hidden folders stay resolvable by id
    assert nl.stems_for_set("nnunet:oracle/oracle_contact") == {"v1"}


@pytest.mark.parametrize("bad", [
    "oracle:", "oracle:a/b", "oracle:..", "nnunet:expA", "nnunet:/s_cc", "nnunet:expA/", "nnunet:../x/y",
    "biapy:x",
])
def test_bad_ids_rejected(loader, bad):
    nl, _, _ = loader
    with pytest.raises(ValueError):
        nl._resolve(bad)
    assert nl.stems_for_set(bad) == set()


def test_biapy_folder_is_top_level_run_dir(monkeypatch, tmp_path):
    pytest.importorskip("tifffile")
    from services import biapy_loader as bl

    base = tmp_path / "metrics" / "biapy"
    nested = base / "run1" / "results" / "run1_0"
    flat = base / "run2"
    monkeypatch.setattr(bl.biapy, "BIAPY_RESULTS_BASES", (base.resolve(),))
    s = bl._with_folder({"id": "x", "name": "metrics/biapy · run1_0", "path": str(nested), "default": True})
    assert (s["folder_name"], s["setting"], s["name"]) == ("run1", "run1_0", "run1 · run1_0")
    assert s["folder"] == str((base / "run1").resolve())
    assert s["default"] is True and s["splits"] == [] and s["best_val"] is False
    s2 = bl._with_folder({"id": "y", "name": "n", "path": str(flat), "default": False})
    assert (s2["folder_name"], s2["setting"]) == ("run2", "run2")


def test_ppp_split_of():
    from services.ppp_loader import _split_of

    exp = Path("/m/ppp/exp1")
    assert _split_of(exp / "test" / "processed" / "8000", exp) == "test"
    assert _split_of(Path("/elsewhere/8000"), exp) == "8000"
