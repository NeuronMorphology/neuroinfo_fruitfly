"""biapy_work_folder/biapy_prep_utils.py: merging per-instance masks into one label volume."""
import sys

import pytest

if sys.version_info < (3, 10):  # the module uses `match` (BiaPy itself needs >= 3.11); e.g. the py3.9 ppp env
    pytest.skip("biapy_work_folder needs Python >= 3.10", allow_module_level=True)

np = pytest.importorskip("numpy")
pytest.importorskip("tifffile")
pytest.importorskip("zarr")


@pytest.fixture
def utils(load_script):
    return load_script("biapy_work_folder/biapy_prep_utils.py")


def stacked():
    """(I=3, Z, Y, X): ch0 binary, ch1 carries id 7 and overlaps ch0 at (0,1,1), ch2 empty."""
    s = np.zeros((3, 2, 4, 4), np.uint8)
    s[0, 0, 0:2, 0:2] = 1
    s[1, 0, 1:3, 1:3] = 7
    return s


def test_merge_keeps_mask_values(utils):
    merged = utils.merge_instance_masks(stacked())
    assert merged.dtype == np.uint16 and merged.shape == (2, 4, 4)
    assert merged[0, 0, 0] == 1
    assert merged[0, 2, 2] == 7
    assert merged[0, 1, 1] == 7        # later channel wins on overlap
    assert not merged[1].any()


def test_merge_unique_ids(utils):
    merged = utils.merge_instance_masks(stacked(), unique_ids=True)
    assert merged[0, 0, 0] == 1
    assert merged[0, 2, 2] == 2
    assert merged[0, 1, 1] == 2
    assert set(np.unique(merged)) == {0, 1, 2}  # empty ch2 adds no id
