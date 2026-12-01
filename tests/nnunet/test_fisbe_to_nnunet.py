"""nnunet_work_folder/fisbe_to_nnunet.py: region labels (neuron / contact / overlap) and case conversion."""
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")

FULL = (slice(None),) * 3


@pytest.fixture
def nn(load_script):
    return load_script("nnunet_work_folder/fisbe_to_nnunet.py")


def label_gt():
    """[4, Z, Y, X]: A touches B, C overlaps the end of B, D is isolated (all in plane z=2)."""
    gt = np.zeros((4, 5, 12, 12), np.uint8)
    gt[0, 2, 1, 1:5] = 1     # A
    gt[1, 2, 2, 1:10] = 1    # B
    gt[2, 2, 2, 8:10] = 1    # C (same voxels as B at x=8,9)
    gt[3, 2, 9, 1:10] = 1    # D
    return gt


def test_build_label_regions(nn):
    lab = nn.build_label(label_gt(), FULL, contact_radius=1)
    exp = np.zeros((5, 12, 12), np.uint8)
    exp[2, 1, 1:5] = 2       # A: every voxel is next to B
    exp[2, 2, 1:6] = 2       # B within 1 voxel of A
    exp[2, 2, 6] = 1         # B, 2 voxels from A and from C
    exp[2, 2, 7] = 2         # B next to C
    exp[2, 2, 8:10] = 3      # B and C overlap
    exp[2, 9, 1:10] = 1      # D
    assert lab.dtype == np.uint8
    np.testing.assert_array_equal(lab, exp)


def test_contact_radius_widens_band(nn):
    lab1 = nn.build_label(label_gt(), FULL, contact_radius=1)
    lab2 = nn.build_label(label_gt(), FULL, contact_radius=2)
    assert lab1[2, 2, 6] == 1 and lab2[2, 2, 6] == 2
    assert (lab2[2, 9] <= 1).all()  # D stays plain neuron
    assert ((lab1 > 0) == (lab2 > 0)).all()


def test_build_label_on_slice(nn):
    sl = (slice(2, 3), slice(0, 4), slice(0, 6))
    lab = nn.build_label(label_gt(), sl)
    assert lab.shape == (1, 4, 6)
    np.testing.assert_array_equal(lab, nn.build_label(label_gt(), FULL)[sl])


@pytest.mark.parametrize("voxel, expected", [
    ((10, 20, 30), [10, 20, 30]),   # inside: unchanged
    ((2, 2, 2), [8, 8, 8]),         # clipped so the 16^3 crop stays inside
    ((35, 20, 20), [32, 20, 20]),   # found in the second 32-slice chunk
])
def test_find_center(nn, voxel, expected):
    numinst = np.zeros((40, 40, 40), np.uint8)
    numinst[voxel] = 2
    assert nn.find_center(numinst, (16, 16, 16)) == expected


def test_find_center_without_overlap_is_volume_centre(nn):
    assert nn.find_center(np.ones((40, 30, 20), np.uint8), (8, 8, 8)) == [20, 15, 10]


@pytest.fixture
def case(tiny_fisbe_zarr, tmp_path):
    zpath = tiny_fisbe_zarr(tmp_path / "case1.zarr")
    out_img, out_lab = tmp_path / "imagesTr", tmp_path / "labelsTr"
    out_img.mkdir()
    out_lab.mkdir()
    return zpath, out_img, out_lab


def test_convert_case_writes_images_labels_and_sidecars(nn, case):
    zpath, out_img, out_lab = case
    job = (str(zpath), str(out_img), str(out_lab), None, False, None, 1)
    name, status, counts = nn.convert_case(job)
    assert (name, status) == ("case1", "written")

    g = zarr.open(str(zpath), mode="r")
    for ch in range(3):
        np.testing.assert_array_equal(tifffile.imread(out_img / f"case1_{ch:04d}.tif"), g["volumes/raw"][ch])
    lab = tifffile.imread(out_lab / "case1.tif")
    np.testing.assert_array_equal(lab, nn.build_label(g["volumes/gt_instances"][:], FULL))
    assert set(np.unique(lab)) == {0, 1, 2, 3}
    assert counts == np.bincount(lab.ravel(), minlength=4).tolist()
    for d in (out_img, out_lab):
        assert json.loads((d / "case1.json").read_text()) == {"spacing": nn.SPACING}

    nn.check_folder(str(out_img), ["case1"], 3)
    nn.check_folder(str(out_lab), ["case1"], 0)
    assert nn.convert_case(job) == ("case1", "skipped", None)


def test_convert_case_crop_centres_on_overlap(nn, case):
    zpath, out_img, out_lab = case
    # Z=6, not 3 or 4: tifffile would store a (3|4, Y, X) stack as planar RGB.
    name, status, _ = nn.convert_case((str(zpath), str(out_img), str(out_lab), (6, 6, 6), False, None, 1))
    lab = tifffile.imread(out_lab / "case1.tif")
    assert lab.shape == (6, 6, 6)
    assert tifffile.imread(out_img / "case1_0000.tif").shape == (6, 6, 6)
    assert 3 in lab


def test_check_folder_catches_missing_sidecar(nn, case):
    zpath, out_img, out_lab = case
    nn.convert_case((str(zpath), str(out_img), str(out_lab), None, False, None, 1))
    (out_lab / "case1.json").unlink()
    with pytest.raises(AssertionError, match="sidecar"):
        nn.check_folder(str(out_lab), ["case1"], 0)
