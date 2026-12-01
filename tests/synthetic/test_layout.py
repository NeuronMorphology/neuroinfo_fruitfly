"""synthetic/simple_tubes/layout.py: sample names, fixed splits and the symlink skeleton."""
import json
import os

import pytest

from synthetic.simple_tubes import layout


def test_sample_name_is_zero_padded():
    assert layout.sample_name(0) == "tube_00000"
    assert layout.sample_name(1234) == "tube_01234"


@pytest.mark.parametrize("text, expected", [("800,100,100", (800, 100, 100)), ("0,1,0", (0, 1, 0))])
def test_parse_split_counts(text, expected):
    assert layout.parse_split_counts(text) == expected


@pytest.mark.parametrize("text", ["1,2", "1,2,3,4", "1,-1,2"])
def test_parse_split_counts_rejects_bad_input(text):
    with pytest.raises(ValueError):
        layout.parse_split_counts(text)


@pytest.mark.parametrize("index, split", [(0, "train"), (799, "train"), (800, "val"),
                                          (899, "val"), (900, "test"), (999, "test")])
def test_split_of_default_edges(index, split):
    assert layout.split_of(index) == split


@pytest.mark.parametrize("index", [-1, 1000])
def test_split_of_out_of_range(index):
    with pytest.raises(ValueError):
        layout.split_of(index)


def test_zarr_relpath():
    assert layout.zarr_relpath(5, (2, 2, 2)) == os.path.join("test", "tube_00005.zarr")


def test_sample_list_text_limits_train_but_keeps_indices():
    text = layout.sample_list_text((2, 1, 1), dataset="simple_t", max_train=1)
    assert text == ("(1) samples for simple_t:\n\ntrain:\ntube_00000\n\n"
                    "val:\ntube_00002\n\ntest:\ntube_00003\n")


def _link(path):
    assert os.path.islink(path), f"{path} is not a symlink"
    return os.readlink(path)


def test_write_skeleton_layout(tmp_path):
    ds = tmp_path / "simple_t"
    fg = tmp_path / "derived" / "fg_points" / "simple_t"
    counts = (2, 1, 1)
    n = layout.write_skeleton(str(ds), counts, mount="/mnt_t", dataset="simple_t", fg_dir=str(fg))

    assert n == 2  # val + test zarrs; train is one symlink
    assert _link(ds / "train") == "/mnt_t/train"
    assert _link(ds / "meta") == "/mnt_t/meta"
    assert _link(fg) == "/mnt_t/fg_points"
    for index, split in ((2, "val"), (3, "test")):
        z = ds / split / f"tube_{index:05d}.zarr"
        assert json.loads((z / ".zgroup").read_text()) == {"zarr_format": 2}
        assert json.loads((z / ".zattrs").read_text()) == layout.BASE_ATTRS
        for arr in layout.ARRAYS:
            assert _link(z / "volumes" / arr) == f"/mnt_t/{split}/{z.name}/volumes/{arr}"
    assert (ds / "sample_list_per_split.txt").read_text() == layout.sample_list_text(counts, "simple_t")


def test_write_skeleton_is_idempotent_and_guards_links(tmp_path):
    ds = str(tmp_path / "simple_t")
    assert layout.write_skeleton(ds, (1, 1, 0), mount="/mnt_a") == 1
    assert layout.write_skeleton(ds, (1, 1, 0), mount="/mnt_a") == 1  # same links: no error
    with pytest.raises(FileExistsError):
        layout.write_skeleton(ds, (1, 1, 0), mount="/mnt_b")
    layout.write_skeleton(ds, (1, 1, 0), mount="/mnt_b", overwrite=True)
    assert _link(os.path.join(ds, "train")) == "/mnt_b/train"


def test_write_skeleton_without_train(tmp_path):
    ds = tmp_path / "simple_t"
    layout.write_skeleton(str(ds), (0, 1, 1), mount="/mnt_t")
    assert not os.path.lexists(ds / "train")
    assert (ds / "val" / "tube_00000.zarr").is_dir()
