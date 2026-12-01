"""web/server/services/sample_list.py: dataset discovery under DATASETS_ROOT (no fastapi needed)."""
from pathlib import Path

import pytest

LEGACY_LIST = Path(__file__).resolve().parents[1] / "fixtures" / "legacy_sample_list.txt"


@pytest.fixture
def root(datasets_tree, tmp_path):
    root = datasets_tree({
        "fisbe/completely/train": ["c_train_1", "c_train_0"],
        "fisbe/partly/test": ["p_test_0"],
        "synthetic/simple_v2/test": ["tube_00010", "tube_00011.zarr.partial"],
        "synthetic/zz_custom/val": ["z0"],
        "synthetic/aa_custom/train": ["a0"],
        "synthetic/empty_ds/train": [],
        "flylight/simple_v2/test": ["dup0"],       # same name as synthetic/simple_v2: ignored
        "flylight/himanshu_20x/test": ["h0"],
        "derived/nnUNet_raw/train": ["n0"],        # derived/ is never scanned
    })
    png_dir = root / "fisbe" / "mips" / "completely" / "train"  # no <split>/*.zarr: not a dataset
    png_dir.mkdir(parents=True)
    (png_dir / "x.png").write_bytes(b"")
    return root


def test_dataset_names_in_display_order(sample_list, root):
    sl = sample_list(root)
    # KNOWN_DATASETS order first, then unknown names alphabetically.
    assert sl.dataset_names() == ("completely", "partly", "simple_v2",
                                  "aa_custom", "himanshu_20x", "zz_custom")


def test_samples_sorted_and_partial_skipped(sample_list, root):
    sl = sample_list(root)
    got = [(e.dataset, e.split, e.name) for e in sl.get_samples()]
    assert got == [
        ("completely", "train", "c_train_0"),
        ("completely", "train", "c_train_1"),
        ("partly", "test", "p_test_0"),
        ("simple_v2", "test", "tube_00010"),
        ("aa_custom", "train", "a0"),
        ("himanshu_20x", "test", "h0"),
        ("zz_custom", "val", "z0"),
    ]
    assert all(e.path_exists for e in sl.get_samples())


def test_duplicate_name_keeps_first_category(sample_list, root):
    sl = sample_list(root)
    entry = sl.find_sample("tube_00010", dataset="simple_v2")
    assert sl.sample_zarr_path(entry) == root / "synthetic" / "simple_v2" / "test" / "tube_00010.zarr"
    assert sl.find_sample("dup0") is None


def test_completely_resolves_to_fisbe_root(sample_list, root):
    sl = sample_list(root)
    entry = sl.find_sample("c_train_0")
    assert entry.dataset == "completely"
    assert sl.sample_zarr_path(entry) == root / "fisbe" / "completely" / "train" / "c_train_0.zarr"
    assert sl.namespaced_stem(entry) == "completely/c_train_0"


def test_find_sample_respects_dataset(sample_list, root):
    sl = sample_list(root)
    assert sl.find_sample("tube_00010", dataset="partly") is None
    assert sl.find_sample("nope") is None


def test_legacy_list_only_fills_missing_splits(sample_list, root):
    sl = sample_list(root, legacy_list=LEGACY_LIST)
    legacy = {(e.dataset, e.split, e.name) for e in sl.get_split_records() if not e.path_exists}
    # completely/train is on disk, so its legacy name is dropped; completely/val and simple_v1 are not.
    assert legacy == {("completely", "val", "legacy_c_val"), ("simple_v1", "test", "tube_00001")}
    assert "simple_v1" in sl.record_dataset_names()
    assert "simple_v1" not in sl.dataset_names()          # legacy entries never reach the sidebar
    assert sl.find_sample("legacy_c_val") is None


def test_scan_is_cached_until_refresh(sample_list, root, datasets_tree):
    sl = sample_list(root)
    before = sl.get_samples()
    datasets_tree({"fisbe/partly/test": ["p_test_1"]}, root=root)
    assert sl.get_samples() == before
    assert ("partly", "p_test_1") in {(e.dataset, e.name) for e in sl.refresh_samples()}
