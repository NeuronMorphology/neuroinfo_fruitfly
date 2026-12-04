"""nnunet_work_folder/gt_oracle.py: GT-derived oracle predictions (flat label map, region probabilities)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")


@pytest.fixture
def go(load_script):
    return load_script("nnunet_work_folder/gt_oracle.py")


def stack():
    """[3, Z, Y, X]: big B (x 0..9) shares x=8,9 with small C; A is separate; values 0/1 like FISBe channels."""
    gt = np.zeros((3, 2, 6, 12), np.uint8)
    gt[0, 1, 0, 0:4] = 1      # A, 4 voxels
    gt[1, 1, 3, 0:10] = 1     # B, 10 voxels
    gt[2, 1, 3, 8:11] = 1     # C, 3 voxels, overlaps B at x=8,9
    return gt


def test_flatten_keeps_channel_ids_and_smallest_wins_overlap(go):
    out = go.flatten_instances(stack())
    assert out.dtype == np.uint32 and out.shape == (2, 6, 12)
    assert set(np.unique(out)) == {0, 1, 2, 3}
    assert (out[1, 0, 0:4] == 1).all()
    assert (out[1, 3, 0:8] == 2).all()
    assert (out[1, 3, 8:11] == 3).all()       # shared voxels go to the smaller instance C


def test_flatten_tie_goes_to_lower_channel(go):
    gt = np.zeros((2, 1, 1, 4), np.uint8)
    gt[0, 0, 0, 0:2] = 1
    gt[1, 0, 0, 1:3] = 1
    assert go.flatten_instances(gt)[0, 0].tolist() == [1, 1, 2, 0]


def test_flatten_accepts_uid_channels_and_zarr(go, tmp_path):
    gt = stack() * np.arange(1, 4, dtype=np.uint8)[:, None, None, None]   # channel i holds value i+1
    z = zarr.open(str(tmp_path / "gt.zarr"), mode="w", shape=gt.shape, dtype=gt.dtype)
    z[:] = gt
    assert np.array_equal(go.flatten_instances(z), go.flatten_instances(stack()))


def test_oracle_probs_nested_regions(go):
    lab = np.array([[[0, 1, 2, 3]]], np.uint8)
    p = go.oracle_probs(lab)
    assert p.dtype == np.float16 and p.shape == (3, 1, 1, 4)
    assert p[:, 0, 0].tolist() == [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
