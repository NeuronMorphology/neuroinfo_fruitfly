"""nnunet_work_folder/zarr_to_nnunet_infer.py: GT-less zarr -> nnU-Net Tiff3DIO input (per-case convert)."""
import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
tifffile = pytest.importorskip("tifffile")
zarr = pytest.importorskip("zarr")


@pytest.fixture
def zi(load_script):
    return load_script("nnunet_work_folder/zarr_to_nnunet_infer.py")


def _zarr(path, key, data, voxel_xyz=(0.44, 0.5, 0.6)):
    g = zarr.open(str(path), mode="w")
    g.attrs["voxel_size_um"] = list(voxel_xyz)
    g.create_dataset(key, data=data)
    return path


def _args(out, array="volumes/raw", spacing_attr="voxel_size_um"):
    return SimpleNamespace(out=str(out), overwrite=False, spacing=None, spacing_attr=spacing_attr, array=array)


def test_standardized_only_zarr(zi, tmp_path):
    vol = np.arange(3 * 4 * 5 * 6, dtype=np.uint8).reshape(3, 4, 5, 6)
    z = _zarr(tmp_path / "case.zarr", "volumes/raw_normalized", vol)
    out = tmp_path / "imagesTs"
    out.mkdir()
    name, status, shape, spacing = zi.convert_case((str(z), _args(out, array="volumes/raw_normalized")))
    assert (name, status, shape) == ("case", "written", (4, 5, 6))
    assert spacing == [0.6, 0.5, 0.44]  # attr X Y Z -> sidecar Z Y X
    for ch in range(3):
        t = tifffile.imread(out / f"case_{ch:04d}.tif")
        assert t.dtype == np.uint8 and np.array_equal(t, vol[ch])
    assert json.loads((out / "case.json").read_text()) == {"spacing": [0.6, 0.5, 0.44]}
    # second call skips the finished case
    assert zi.convert_case((str(z), _args(out, array="volumes/raw_normalized")))[1] == "skipped"


def test_default_array_is_raw(zi, tmp_path):
    z = _zarr(tmp_path / "case.zarr", "volumes/raw_normalized", np.zeros((3, 2, 2, 2), np.uint8))
    out = tmp_path / "imagesTs"
    out.mkdir()
    with pytest.raises(KeyError):
        zi.convert_case((str(z), _args(out)))
    assert not (out / "case.json").exists()
