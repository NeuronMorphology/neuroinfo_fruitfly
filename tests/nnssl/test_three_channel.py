"""3-channel MAE pilot (2026-12-03): fork patches + helpers. Needs env/nnssl.ext3; skipped elsewhere.

Covers the nnssl-novabro patches (multi-file channel reading in preprocess_and_save, shared nonzero mask in
normalize_arr), MAEMSELossAllChannels, the fisbe_to_nnssl_3ch helpers and the mae_recon_check crop / MIP helpers.
"""
from types import SimpleNamespace

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("nnssl")
torch = pytest.importorskip("torch")


def _write_channels(tmp_path, arr, spacing_xyz=(0.44, 0.44, 0.44)):
    paths = []
    for k, ch in enumerate(arr):
        im = sitk.GetImageFromArray(ch)
        im.SetSpacing(spacing_xyz)
        paths.append(str(tmp_path / f"case_c{k}.nii.gz"))
        sitk.WriteImage(im, paths[-1])
    return paths


def _config(n_ch):
    return SimpleNamespace(normalization_schemes=["ZScoreNormalization"] * n_ch, use_mask_for_norm=[False] * n_ch)


def test_normalize_arr_shares_single_nonzero_mask():
    from nnssl.preprocessing.preprocessors.normalize import normalize_arr

    rng = np.random.default_rng(0)
    data = rng.normal([[[[5.0]]], [[[50.0]]], [[[500.0]]]], [[[[1.0]]], [[[10.0]]], [[[100.0]]]], (3, 4, 5, 6))
    data = data.astype(np.float32)
    mask = np.zeros((1, 4, 5, 6), np.int8)   # what crop_to_nonzero returns: one mask for all channels
    out = normalize_arr(data.copy(), mask, ["ZScoreNormalization"] * 3, [False] * 3)
    np.testing.assert_allclose(out.reshape(3, -1).mean(1), 0, atol=1e-4)
    np.testing.assert_allclose(out.reshape(3, -1).std(1), 1, atol=1e-3)


def test_preprocess_and_save_reads_channel_paths(tmp_path, monkeypatch):
    import blosc2
    from nnssl.data.raw_dataset import AssociatedMasks, IndependentImage
    from nnssl.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnssl.preprocessing.preprocessors import default_preprocessor as dp
    from nnssl.preprocessing.preprocessors.no_resampling_preprocessor import no_resample_preprocess_case

    rng = np.random.default_rng(1)
    # >= ~40 voxels per axis: stock comp_blosc2_params fails on tiny volumes (IndexError, also for 1 channel)
    arr = np.zeros((3, 42, 46, 50), np.uint16)
    arr[:, 1:41, 1:45, 1:49] = rng.integers(1, 4000, (3, 40, 44, 48))
    arr[1] //= 7
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = _write_channels(raw, arr)
    monkeypatch.setenv("nnssl_raw", str(raw))
    rel = ["$nnssl_raw/" + p.split("/")[-1] for p in paths]   # the form the converter stores

    img = IndependentImage(collection_index=604, collection_name="Dataset604_T", dataset_index="ds", dataset_name="ds",
                           session_id="ses-DEFAULT", subject_id="case", image_name="case.nii.gz",
                           image_path=paths[0], image_modality="MCFO_3ch", associated_masks=AssociatedMasks(),
                           image_info={"channel_paths": rel})
    plan = SimpleNamespace(image_reader_writer_class=lambda: SimpleITKIO, transpose_forward=[0, 1, 2])
    ok = dp.preprocess_and_save(img, str(tmp_path / "pp"), plan, _config(3), verbose=False,
                                pp_case_func=no_resample_preprocess_case)
    assert ok
    out = blosc2.open(str(tmp_path / "pp" / img.get_output_path("image", ".b2nd")), mode="r")[:]
    assert out.shape == (3, 40, 44, 48)   # cropped to the union nonzero box, channels kept
    np.testing.assert_allclose(out.reshape(3, -1).mean(1), 0, atol=1e-4)
    # channel order and content kept: z-scored input channel k == output channel k
    for k in range(3):
        x = arr[k, 1:41, 1:45, 1:49].astype(np.float64)
        np.testing.assert_allclose(out[k], (x - x.mean()) / max(x.std(), 1e-8), atol=1e-4)

    # without channel_paths: unchanged single-file behaviour
    img1 = IndependentImage(**{**img.__dict__, "image_name": "single.nii.gz", "image_info": None})
    assert dp.preprocess_and_save(img1, str(tmp_path / "pp"), plan, _config(1), verbose=False,
                                  pp_case_func=no_resample_preprocess_case)
    assert blosc2.open(str(tmp_path / "pp" / img1.get_output_path("image", ".b2nd")), mode="r").shape[0] == 1


def test_mae_loss_all_channels():
    from nnssl.training.loss.mse_loss import MAEMSELoss
    from nnssl.training.nnsslTrainer.masked_image_modeling.FISBeMAETrainer import MAEMSELossAllChannels

    g = torch.Generator().manual_seed(0)
    out1, tgt1 = torch.randn(2, 1, 8, 8, 8, generator=g), torch.randn(2, 1, 8, 8, 8, generator=g)
    mask = (torch.rand(2, 1, 8, 8, 8, generator=g) > 0.75).float()
    new, stock = MAEMSELossAllChannels(), MAEMSELoss()
    assert torch.allclose(new(out1, tgt1, mask), stock(out1, tgt1, mask))           # C = 1: identical
    out3, tgt3 = out1.repeat(1, 3, 1, 1, 1), tgt1.repeat(1, 3, 1, 1, 1)
    assert torch.allclose(new(out3, tgt3, mask), stock(out1, tgt1, mask))           # 3 equal channels: same value
    assert torch.allclose(stock(out3, tgt3, mask), 3 * stock(out1, tgt1, mask))     # the bug it fixes
    hid = (mask == 0).expand_as(tgt3)
    out3 = torch.randn(2, 3, 8, 8, 8, generator=g)
    assert torch.allclose(new(out3, tgt3, mask), ((out3 - tgt3) ** 2)[hid].mean())


def test_3ch_trainer_classes():
    from nnssl.training.nnsslTrainer.masked_image_modeling import FISBeMAETrainer as m

    for name in ("FISBeMAE3chTrainer", "FISBeMAE3chTrainer_smoke", "FISBeMAE3chTrainer_180ep"):
        cls = getattr(m, name)
        assert issubclass(cls, m.FISBeMAETrainer)
        assert cls.build_loss is m.FISBeMAE3chTrainer.build_loss


def test_converter_helpers(load_script):
    conv = load_script("nnssl_work_folder/fisbe_to_nnssl_3ch.py")
    assert conv.subject_case("Dataset601_FISBeCompletelyMAE__fisbe_completely__R22C03-20180918_66_J2") \
        == "R22C03-20180918_66_J2"
    assert conv.raw_relative("/a/raw/D601/imagesTr/x_c0.nii.gz", "/a/raw") == "$nnssl_raw/D601/imagesTr/x_c0.nii.gz"
    assert conv.raw_relative("/elsewhere/x.nii.gz", "/a/raw") == "/elsewhere/x.nii.gz"


def test_recon_check_helpers(load_script):
    rc = load_script("nnssl_work_folder/mae_recon_check.py")
    vol = np.arange(3 * 10 * 12 * 14, dtype=np.float32).reshape(3, 10, 12, 14)
    x, lo = rc.crop_at(vol, [9, 0, 7], (4, 4, 4))
    assert x.shape == (3, 4, 4, 4) and lo == [6, 0, 5]
    assert rc.mip_image(x[:1].max(1), [1.0]).shape == (4, 4)          # 1 channel: grey image
    rgb = rc.mip_image(x.max(1), [1e9, 1e9, 1e9])
    assert rgb.shape == (4, 4, 3) and rgb.min() >= 0 and rgb.max() <= 1
