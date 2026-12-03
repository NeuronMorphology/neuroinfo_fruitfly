"""PatchPerPix-novabro/experiments/flylight/dataset_paths.py: bare dataset name -> datasets/<category>/<name>."""
import os

import pytest


@pytest.fixture
def dp(load_script):
    return load_script("PatchPerPix-novabro/experiments/flylight/dataset_paths.py")


@pytest.fixture
def root(datasets_tree):
    return datasets_tree({
        "fisbe/completely/train": ["a"],
        "synthetic/simple_v2/val": ["b"],
        "flylight/himanshu_20x/test": ["c"],
        "derived/fg_points/completely": [],
    })


def test_categories_match_bash_and_web(dp, repo_root):
    """Same category list as sbatch/datasets.sh and the web server."""
    sh = (repo_root / "sbatch" / "datasets.sh").read_text()
    assert "DATASET_CATEGORIES=(%s)" % " ".join(dp.CATEGORIES) in sh


def test_default_root_is_repo_datasets(dp, repo_root):
    assert dp.DEFAULT_DATASETS_ROOT == str(repo_root / "datasets")
    assert dp.fg_points_dir() == str(repo_root / "datasets" / "derived" / "fg_points")


@pytest.mark.parametrize("name, cat", [
    ("completely", "fisbe"), ("simple_v2", "synthetic"), ("himanshu_20x", "flylight")])
def test_find_dataset_dir(dp, root, name, cat):
    assert dp.find_dataset_dir(str(root), name) == str(root / cat / name)
    assert dp.dataset_category(str(root), name) == cat
    assert dp.dataset_split_dir(str(root), name, "test") == str(root / cat / name / "test")


def test_derived_is_not_a_category(dp, root):
    assert dp.find_dataset_dir(str(root), "fg_points") is None


def test_missing_dataset(dp, root):
    assert dp.find_dataset_dir(str(root), "nope") is None
    with pytest.raises(FileNotFoundError, match="nope"):
        dp.dataset_dir(str(root), "nope")
    split_dir = dp.dataset_split_dir(str(root), "nope", "val")
    assert not os.path.isdir(split_dir) and split_dir.endswith(os.path.join("nope", "val"))


def test_duplicate_and_bad_names(dp, root):
    (root / "flylight" / "completely").mkdir()
    with pytest.raises(ValueError, match="several categories"):
        dp.find_dataset_dir(str(root), "completely")
    for bad in ("", "fisbe/completely", "..", "."):
        with pytest.raises(ValueError):
            dp.find_dataset_dir(str(root), bad)


def test_datasets_root(dp, tmp_path):
    assert dp.datasets_root({"datasets_root": "/x/datasets"}) == "/x/datasets"
    assert dp.datasets_root({"data": {"datasets_root": "/x/datasets"}}) == "/x/datasets"
    # datasets_root wins over a legacy fisbe_root merged in from an old config
    assert dp.datasets_root({"datasets_root": "/y", "fisbe_root": "/x/fisbe"}) == "/y"
    assert dp.datasets_root({"fisbe_root": "/x/repo/fisbe/"}) == "/x/repo/datasets"
    assert dp.datasets_root({}) == dp.DEFAULT_DATASETS_ROOT
    assert dp.datasets_root(None) == dp.DEFAULT_DATASETS_ROOT
    with pytest.raises(ValueError, match="flat root"):
        dp.datasets_root({"fisbe_root": "/tmp/ppp_data"})
