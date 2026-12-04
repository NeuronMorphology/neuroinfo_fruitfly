"""float16 storage of nnssl preprocessed data (2026-12-03). Needs env/nnssl.ext3; skipped elsewhere.

Covers the nnssl-novabro patches (ConfigurationPlan.storage_dtype, cast_for_storage in preprocess_and_save, float32
batches from the data loaders) and nnssl_work_folder/b2nd_to_float16.py.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("nnssl")
blosc2 = pytest.importorskip("blosc2")

SHAPE = (1, 42, 46, 50)   # >= ~40 voxels per axis: stock comp_blosc2_params fails on tiny volumes


def _zscored(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.3, 20.0, SHAPE)
    return ((x - x.mean()) / x.std()).astype(np.float32)


def _save(path_trunc, arr):
    from nnssl.data.dataloading.dataset import nnSSLDatasetBlosc2

    blocks, chunks = nnSSLDatasetBlosc2.comp_blosc2_params(arr.shape, (160, 160, 160), arr.itemsize)
    nnSSLDatasetBlosc2.save_case(arr, None, None, {"spacing": [0.44] * 3}, str(path_trunc), str(path_trunc) + "_anon",
                                 str(path_trunc) + "_anat", chunks=chunks, blocks=blocks)


def _plans_dict():
    conf = dict(data_identifier="nnsslPlans_median", preprocessor_name="DefaultPreprocessor", spacing_style="median",
                normalization_schemes=["ZScoreNormalization"], use_mask_for_norm=[False],
                resampling_fn_data="resample_data_or_seg_to_shape", resampling_fn_data_kwargs={"order": 1},
                resampling_fn_mask="resample_data_or_seg_to_shape", resampling_fn_mask_kwargs={"order": 1},
                spacing=[0.44] * 3, patch_size=None)
    return dict(dataset_name="Dataset699_T", plans_name="nnsslPlans", original_median_spacing_after_transp=[1, 1, 1],
                image_reader_writer="SimpleITKIO", transpose_forward=[0, 1, 2], transpose_backward=[0, 1, 2],
                configurations={"median": conf}, experiment_planner_used="ExperimentPlanner")


def test_configuration_plan_storage_dtype():
    from nnssl.experiment_planning.experiment_planners.plan import Plan

    plans = _plans_dict()
    assert Plan.from_dict(json.loads(json.dumps(plans))).configurations["median"].storage_dtype == "float32"
    plans["configurations"]["median_f16"] = {**plans["configurations"]["median"], "storage_dtype": "float16"}
    plan = Plan.from_dict(plans)
    assert plan.configurations["median_f16"].storage_dtype == "float16"
    assert plan.configurations["median"].storage_dtype == "float32"
    assert plan._json_serializable()["configurations"]["median_f16"]["storage_dtype"] == "float16"


def test_cast_for_storage():
    from nnssl.preprocessing.preprocessors.default_preprocessor import cast_for_storage

    x = _zscored()
    assert cast_for_storage(x, "float32") is x                       # stock path untouched
    h = cast_for_storage(x, "float16")
    assert h.dtype == np.float16 and np.array_equal(h, x.astype(np.float16))
    big = x.copy()
    big[0, 0, 0, 0] = 7e4
    with pytest.raises(RuntimeError, match="float16"):
        cast_for_storage(big, "float16")
    with pytest.raises(ValueError):
        cast_for_storage(x, "bfloat16")


def test_preprocess_and_save_storage_dtype(tmp_path):
    from nnssl.data.raw_dataset import AssociatedMasks, IndependentImage
    from nnssl.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnssl.preprocessing.preprocessors import default_preprocessor as dp
    from nnssl.preprocessing.preprocessors.no_resampling_preprocessor import no_resample_preprocess_case

    rng = np.random.default_rng(1)
    arr = rng.integers(1, 4000, SHAPE[1:]).astype(np.uint16)
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing((0.44, 0.44, 0.44))
    sitk.WriteImage(im, str(tmp_path / "case.nii.gz"))
    plan = SimpleNamespace(image_reader_writer_class=lambda: SimpleITKIO, transpose_forward=[0, 1, 2])
    out = {}
    for dtype in (None, "float16"):
        img = IndependentImage(collection_index=699, collection_name="Dataset699_T", dataset_index="ds",
                               dataset_name="ds", session_id="ses-DEFAULT", subject_id=f"case_{dtype}",
                               image_name="case.nii.gz", image_path=str(tmp_path / "case.nii.gz"),
                               image_modality="MCFO", associated_masks=AssociatedMasks(), image_info=None)
        cfg = SimpleNamespace(normalization_schemes=["ZScoreNormalization"], use_mask_for_norm=[False])
        if dtype:
            cfg.storage_dtype = dtype   # without the attribute: stock float32
        assert dp.preprocess_and_save(img, str(tmp_path / "pp"), plan, cfg, verbose=False,
                                      pp_case_func=no_resample_preprocess_case)
        out[dtype] = blosc2.open(str(tmp_path / "pp" / img.get_output_path("image", ".b2nd")), mode="r")[:]
    assert out[None].dtype == np.float32 and out["float16"].dtype == np.float16
    assert np.array_equal(out["float16"], out[None].astype(np.float16))


def test_loaders_return_float32(tmp_path):
    from nnssl.data.dataloading.dataset import nnSSLDatasetBlosc2
    from nnssl.ssl_data.dataloading.data_loader_3d import nnsslCenterCropDataLoader3D, nnsslDataLoader3D

    h = _zscored().astype(np.float16)
    _save(tmp_path / "img", h)

    class OneImage(nnSSLDatasetBlosc2):   # skips the Collection plumbing; returns what load_case returns
        def __init__(self):
            self.image_identifiers = ["img"]

        def __getitem__(self, key):
            return blosc2.open(str(tmp_path / "img.b2nd"), mode="r", mmap_mode="r"), None, None, {}

    full = SHAPE[1:]
    for cls in (nnsslDataLoader3D, nnsslCenterCropDataLoader3D):
        batch = cls(OneImage(), 1, full, full).generate_train_batch()["data"]
        assert batch.dtype == np.float32, cls.__name__
        np.testing.assert_array_equal(batch[0], h.astype(np.float32))


def test_b2nd_to_float16_helpers(load_script):
    conv = load_script("nnssl_work_folder/b2nd_to_float16.py")

    plans = _plans_dict()
    new = conv.add_config(plans, "median", "median_f16")
    c = new["configurations"]["median_f16"]
    assert c["data_identifier"] == "nnsslPlans_median_f16" and c["storage_dtype"] == "float16"
    assert c["spacing"] == plans["configurations"]["median"]["spacing"]
    assert "median_f16" not in plans["configurations"]                      # input not modified
    assert conv.add_config(new, "median", "median_f16") == new              # idempotent
    with pytest.raises(KeyError):
        conv.add_config(plans, "noresample", "noresample_f16")

    img = {"image_path": "$nnssl_preprocessed/D/nnsslPlans_median/D/ds/s/ses-DEFAULT/s_c0", "name": "s_c0.nii.gz"}
    pre = {"datasets": {"ds": {"subjects": {"s": {"sessions": {"ses-DEFAULT": {"images": [img]}}}}}}}
    moved = conv.repoint_pretrain(pre, "nnsslPlans_median", "nnsslPlans_median_f16")
    assert next(conv.iter_images(moved))["image_path"] == \
        "$nnssl_preprocessed/D/nnsslPlans_median_f16/D/ds/s/ses-DEFAULT/s_c0"
    assert next(conv.iter_images(pre))["image_path"] == img["image_path"]  # input not modified
    with pytest.raises(ValueError):
        conv.repoint_pretrain(pre, "nnsslPlans_noresample", "x")


def test_b2nd_to_float16_convert_one(tmp_path, load_script):
    import pickle

    conv = load_script("nnssl_work_folder/b2nd_to_float16.py")
    x = _zscored(3)
    (tmp_path / "src").mkdir()
    _save(tmp_path / "src" / "img", x)
    dst = tmp_path / "dst" / "sub" / "img"
    r = conv.convert_one((str(tmp_path / "src" / "img"), str(dst), False))
    assert r["status"] == "done" and r["shape"] == list(SHAPE)
    out = blosc2.open(str(dst) + ".b2nd", mode="r")
    assert out.dtype == np.float16 and np.array_equal(out[:], x.astype(np.float16))
    assert pickle.load(open(str(dst) + ".pkl", "rb")) == {"spacing": [0.44] * 3}
    assert not list((tmp_path / "dst").rglob("*.tmp*"))
    assert conv.convert_one((str(tmp_path / "src" / "img"), str(dst), False))["status"] == "skip"
    assert conv.convert_one((str(tmp_path / "src" / "img"), str(dst), True))["status"] == "done"
