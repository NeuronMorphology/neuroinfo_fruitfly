"""run_ppp.py list mode on the datasets/<category>/<name> layout (needs the ppp env: torch, PatchPerPix)."""
import os

import pytest


@pytest.fixture
def rp(load_script):
    for mod in ("torch", "gunpowder", "PatchPerPix", "evalinstseg"):
        pytest.importorskip(mod)
    return load_script("PatchPerPix-novabro/experiments/run_ppp.py")


@pytest.fixture
def root(datasets_tree):
    return datasets_tree({
        "fisbe/completely/train": ["c1", "c2"],
        "fisbe/completely/val": ["cv"],
        "synthetic/1k_v1.1/train": ["s1"],
        "synthetic/1k_v1.1/val": ["sv1", "sv2"],
        "flylight/himanshu_20x/test": ["h1"],
    })


def config(root, **data):
    d = {"datasets_root": str(root), "input_format": "zarr", "train_datasets": ["completely"]}
    d.update(data)
    return {"data": d, "training": {}}


def test_resolve_and_list(rp, root):
    c = config(root, test_datasets=["himanshu_20x"])
    assert rp.resolve_split_dirs(c, "test") == [("himanshu_20x", str(root / "flylight/himanshu_20x/test"))]
    assert rp.list_dataset_samples(c, "test") == ["himanshu_20x/h1"]
    assert rp.sample_input_path(c, "himanshu_20x/h1", "test") == str(
        root / "flylight/himanshu_20x/test/h1.zarr")
    rp.ensure_legacy_data_paths(c)
    assert c["data"]["train_data"] == str(root / "fisbe/completely/train")
    assert c["data"]["test_data"] == str(root / "flylight/himanshu_20x/test")


def test_missing_dataset_message(rp, root):
    c = config(root, val_datasets=["nope"])
    with pytest.raises(FileNotFoundError, match="nope"):
        rp.list_dataset_samples(c, "val")


def test_train_files_keep_flat_root_order(rp, root):
    """<dataset>/<file> order: synthetic/1k_v1.1 sorts before fisbe/completely, as under the old fisbe/."""
    c = config(root, train_datasets=["completely", "1k_v1.1"])
    files = rp.get_list_train_files(c)
    assert [os.path.basename(f) for f in files] == ["s1.zarr", "c1.zarr", "c2.zarr"]
    c["data"]["max_val_samples"] = 2
    val = rp.get_list_train_files(c, val=True)
    assert [os.path.basename(f) for f in val] == ["sv1.zarr", "sv2.zarr"]


def test_normalize_legacy_fisbe_root(rp, root):
    legacy = str(root.parent / "fisbe")
    c = {"data": {
        "fisbe_root": legacy,
        "fg_csv_folder": legacy + "/fg_points",
        "train_data": legacy + "/completely/train",
        "test_data": "/elsewhere/test",
    }}
    assert rp.normalize_datasets_root(c) == str(root)
    d = c["data"]
    assert "fisbe_root" not in d and d["datasets_root"] == str(root)
    assert d["fg_csv_folder"] == str(root / "derived" / "fg_points")
    assert d["train_data"] == str(root / "fisbe/completely/train")
    assert d["test_data"] == "/elsewhere/test"


@pytest.mark.data
def test_real_configs_resolve_under_datasets(rp, load_script, repo_root):
    """The live setup01 TOMLs find their datasets under the repo's datasets/ (no fisbe/ shim)."""
    import toml
    if not (repo_root / "datasets/flylight/himanshu_20x/test").is_dir():
        pytest.skip("datasets/flylight/himanshu_20x was deleted 2026-12-04 (MAE clean slate)")
    cp = load_script("sbatch/ppp/ppp_config_path.py")
    cfg = {}
    for name in ("default_l40s.toml", "datasets_test_himanshu_20x.toml"):
        cfg = rp.merge_dicts(cfg, toml.load(cp.resolve_path(name)))
    cfg.setdefault("training", {})
    root = rp.normalize_datasets_root(cfg)
    assert root == str(repo_root / "datasets")
    rp.ensure_legacy_data_paths(cfg)
    assert cfg["data"]["train_data"] == str(repo_root / "datasets/fisbe/completely/train")
    test = rp.list_dataset_samples(cfg, "test")
    assert test and all(s.startswith("himanshu_20x/") for s in test)
    assert rp.sample_input_path(cfg, test[0], "test").startswith(str(repo_root / "datasets/flylight/himanshu_20x/test/"))
    assert len(rp.get_list_train_files(cfg)) == 18  # completely train
