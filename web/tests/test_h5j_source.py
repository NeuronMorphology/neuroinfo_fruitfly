"""Raw .h5j stacks in the web viewer: services/h5j_source.py, the ``h5j`` dataset in sample_list, pairing,
and the raw-units display (volume_pipeline / zarr_reader).

Pure tests run in ``basic``. The zarr_reader tests need zarr 3 and the decode test needs PyAV + the h5j stacks in
downloads/: run them in the web overlay (see README.md, Tests).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from config import REPO_ROOT as REPO  # the neuroinfo_fruitfly checkout; conftest puts server/ on sys.path


def _zarr3():
    zarr = pytest.importorskip("zarr")
    if int(zarr.__version__.split(".")[0]) < 3:
        pytest.skip("web server reads zarr with the zarr 3 API (env webdev)")
    return zarr


def _touch(root: Path, rel: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")
    return p


@pytest.fixture
def h5j_root(tmp_path):
    """downloads/-style tree of empty stacks (the scan only looks at names)."""
    root = tmp_path / "downloads"
    _touch(root, "Rel A/SS1/SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned_stack.h5j")
    _touch(root, "Rel A/SS1/SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned_stack.h5j.partial")
    _touch(root, "Rel A/SS2/SS2-20150101_19_B1-m-20x-vnc-Split_GAL4-unaligned_stack.h5j")
    _touch(root, "Rel A/SS2/SS2.metadata.json")
    _touch(root, "Rel B/SS1/SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned_stack.h5j")  # same image again
    _touch(root, "Rel B/R9/R9-20160101_61_C1-m-40x-central-GAL4-aligned_stack.h5j")
    return root


# ------------------------------------------------------------------ naming / scan

def test_stem_rule_matches_flylight_mcfo():
    pytest.importorskip("h5py")
    if not (REPO / "flylight-mcfo" / "src").is_dir():
        pytest.skip("needs the flylight-mcfo submodule of neuroinfo_fruitfly")
    sys.path.insert(0, str(REPO / "flylight-mcfo" / "src"))
    try:
        from flylight_mcfo.h5j import stem_from_h5j as mcfo_stem
    finally:
        sys.path.pop(0)
    from services.h5j_source import stem_from_h5j

    for name in ("SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned_stack.h5j",
                 "R9-20160101_61_C1-m-40x-central-GAL4-aligned_stack.h5j", "odd_name.h5j"):
        assert stem_from_h5j(name) == mcfo_stem(name)
    assert stem_from_h5j("R9-x-unaligned_stack.h5j") == "R9-x-unaligned"
    assert stem_from_h5j("R9-x-aligned_stack.h5j") == "R9-x"


def test_scan_names_sorted_first_wins(h5j_root):
    from services import h5j_source

    found = h5j_source.scan(h5j_root)
    assert sorted(found) == [
        "R9-20160101_61_C1-m-40x-central-GAL4",
        "SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned",
        "SS2-20150101_19_B1-m-20x-vnc-Split_GAL4-unaligned",
    ]
    # The same stack in two release folders: the first in sorted order wins; .partial is skipped.
    assert found["SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned"].parts[-3] == "Rel A"
    assert h5j_source.scan(h5j_root / "missing") == {}


def test_cache_path_changes_with_source(tmp_path, monkeypatch):
    from services import h5j_source

    monkeypatch.setattr(h5j_source, "H5J_CACHE_DIR", tmp_path / "cache")
    src = _touch(tmp_path, "d/X-unaligned_stack.h5j")
    first = h5j_source.cache_path(src)
    assert first.parent == tmp_path / "cache" and first.name.endswith("_X-unaligned.zarr")
    assert h5j_source.cache_path(src) == first
    src.write_bytes(b"re-downloaded")
    assert h5j_source.cache_path(src) != first


def test_evict_keeps_newest_and_current(tmp_path, monkeypatch):
    import os
    import time

    from services import h5j_source

    cache = tmp_path / "cache"
    monkeypatch.setattr(h5j_source, "H5J_CACHE_DIR", cache)
    monkeypatch.setattr(h5j_source, "H5J_CACHE_KEEP", 2)
    now = time.time()
    for i, name in enumerate(["a.zarr", "b.zarr", "c.zarr", "d.zarr"]):   # a oldest ... d newest
        (cache / name).mkdir(parents=True)
        os.utime(cache / name, (now - 100 + i, now - 100 + i))
    (cache / "old.zarr.partial").mkdir()
    os.utime(cache / "old.zarr.partial", (now - 7200, now - 7200))
    (cache / "new.zarr.partial").mkdir()                                     # a decode in progress
    h5j_source._evict(keep=cache / "a.zarr")
    assert sorted(p.name for p in cache.iterdir()) == ["a.zarr", "c.zarr", "d.zarr", "new.zarr.partial"]


def test_channel_order_and_helpers():
    from services import h5j_source

    assert h5j_source.channel_order(["signal", "signal", "signal", "reference"]) == [0, 1, 2, 3]
    assert h5j_source.channel_order(["reference", "signal", "signal", "signal"]) == [1, 2, 3, 0]
    assert h5j_source.pix_fmt_bits("gray12le") == 12
    assert h5j_source.pix_fmt_bits("gray") == 8
    chan = np.zeros((2, 10, 10), np.uint16)
    chan[0, 0, :5] = [1, 2, 3, 4, 4095]
    stats = h5j_source.channel_stats(chan, slab=1)
    assert stats["min"] == 0 and stats["max"] == 4095 and stats["p50"] == 0 and stats["p99.9"] == 4095
    assert h5j_source.h5j_info({}) is None
    assert h5j_source.h5j_info({"h5j_source": "downloads/x.h5j", "bits": 12})["bits"] == 12


# ------------------------------------------------------------------ sample_list

def test_h5j_dataset_listed(sample_list, datasets_tree, h5j_root, tmp_path, monkeypatch):
    from services import h5j_source

    monkeypatch.setattr(h5j_source, "H5J_CACHE_DIR", tmp_path / "cache")
    root = datasets_tree({"fisbe/completely/train": ["c0"], "flylight/mcfo_x/test": ["m0"]})
    sl = sample_list(root, h5j_root=h5j_root)
    assert sl.dataset_names() == ("completely", "h5j", "mcfo_x")
    h5j = [e for e in sl.get_samples() if e.dataset == "h5j"]
    assert {e.split for e in h5j} == {"test"} and len(h5j) == 3
    name = "SS2-20150101_19_B1-m-20x-vnc-Split_GAL4-unaligned"
    entry = sl.find_sample(name, dataset="h5j")
    src = sl.h5j_source_path(name)
    assert src == h5j_root / "Rel A" / "SS2" / f"{name.removesuffix('-unaligned')}-unaligned_stack.h5j"
    # The sample path is the decode cache (made by ensure_decoded), not the h5j itself.
    assert sl.sample_zarr_path(entry) == h5j_source.cache_path(src)
    assert not sl.sample_zarr_path(entry).exists()


def test_no_h5j_dataset_without_stacks(sample_list, datasets_tree):
    sl = sample_list(datasets_tree({"fisbe/completely/train": ["c0"]}))
    assert "h5j" not in sl.dataset_names()


def test_datasets_folder_named_h5j_wins(sample_list, datasets_tree, h5j_root):
    sl = sample_list(datasets_tree({"flylight/h5j/test": ["z0"]}), h5j_root=h5j_root)
    assert [e.name for e in sl.get_samples() if e.dataset == "h5j"] == ["z0"]
    assert sl.h5j_source_path("SS2-20150101_19_B1-m-20x-vnc-Split_GAL4-unaligned") is None


def test_paired_samples(sample_list, datasets_tree, h5j_root):
    ss1 = "SS1-20140101_19_A1-f-20x-brain-Split_GAL4-unaligned"
    ss2 = "SS2-20150101_19_B1-m-20x-vnc-Split_GAL4-unaligned"
    root = datasets_tree({
        "flylight/mcfo_a/test": [ss1, "renamed"],
        "flylight/mcfo_r044/test": [ss1],
    })
    sl = sample_list(root, h5j_root=h5j_root)

    # h5j -> every converted zarr of the same name, in dataset display order.
    got = sl.paired_samples(sl.find_sample(ss1, dataset="h5j"))
    assert [(e.dataset, e.name) for e in got] == [("mcfo_a", ss1), ("mcfo_r044", ss1)]

    # zarr -> its h5j (by name) and the other converted zarr.
    got = sl.paired_samples(sl.find_sample(ss1, dataset="mcfo_a"))
    assert [(e.dataset, e.name) for e in got] == [("h5j", ss1), ("mcfo_r044", ss1)]

    # A zarr named differently pairs through source_s3_key = the h5j's path under H5J_ROOT.
    renamed = sl.find_sample("renamed", dataset="mcfo_a")
    assert sl.paired_samples(renamed) == []
    key = f"Rel A/SS2/{ss2.removesuffix('-unaligned')}-unaligned_stack.h5j"
    assert [(e.dataset, e.name) for e in sl.paired_samples(renamed, key)] == [("h5j", ss2)]
    assert sl.paired_samples(renamed, "Rel Z/none.h5j") == []


# ------------------------------------------------------------------ raw units / linear display

@pytest.mark.parametrize("attrs,dtype,expected", [
    ({"bits": 8, "raw_u8_shift": 4}, "uint8", {"scale": 16.0, "label": "12-bit", "max": 4095}),
    ({"bits": 16}, "uint16", {"scale": 1 / 16, "label": "12-bit", "max": 4095}),
    ({"bits": 12}, "uint16", {"scale": 1.0, "label": "12-bit", "max": 4095}),
    ({}, "uint16", {"scale": 1.0, "label": "stored", "max": 4095}),          # FISBe
    ({}, "uint8", {"scale": 1.0, "label": "stored", "max": 255}),
    ({"raw_value_max": 15}, "uint8", {"scale": 1.0, "label": "stored", "max": 15}),
    ({}, "float32", {"scale": 1.0, "label": "stored", "max": 1}),
])
def test_raw_units(attrs, dtype, expected):
    from services.volume_pipeline import raw_units

    assert raw_units(attrs, np.dtype(dtype)) == expected


def test_linear_display_maps_pairs_alike():
    from services.volume_pipeline import AUTO_DISPLAY, RawDisplay, display_rgb, display_uint8, to_display_uint8

    raw12 = np.array([[0, 160, 400, 800, 4095]], np.uint16)
    u8 = np.minimum(raw12 >> 4, 255).astype(np.uint8)
    win = RawDisplay("linear", 0.0, 800.0)
    assert display_uint8(raw12, win).tolist() == [[0, 51, 128, 255, 255]]
    # uint8 x16 lands on the same grey as the 12-bit value it came from (multiples of 16 here).
    assert np.array_equal(display_uint8(u8, win, scale=16.0), display_uint8(raw12, win))
    assert np.array_equal(display_uint8(raw12, AUTO_DISPLAY), to_display_uint8(raw12))
    rgb = display_rgb(np.stack([raw12, raw12 // 2, raw12 * 0]), win)
    assert rgb.shape == (1, 5, 3) and rgb[0, 3].tolist() == [255, 128, 0]
    with pytest.raises(ValueError):
        display_uint8(raw12, RawDisplay("linear", 5.0, 5.0))


def _write_raw(zarr, path, raw, attrs):
    root = zarr.open_group(str(path), mode="w")
    root.require_group("volumes").create_array("raw", data=raw, chunks=(1, *raw.shape[1:]))
    root.attrs.update(attrs)
    return path


def test_zarr_reader_linear_pair_and_reference(tmp_path):
    """An h5j-like uint16 zarr and its uint8 >> 4 copy render identically in linear mode; RGB skips reference."""
    zarr = _zarr3()
    from services import zarr_reader as zr
    from services.volume_pipeline import RawDisplay

    rng = np.random.default_rng(0)
    signal = (rng.integers(0, 256, size=(3, 8, 16, 16)) * 16).astype(np.uint16)  # exact in 8 bits
    ref = np.full((1, 8, 16, 16), 4095, np.uint16)
    h5j = _write_raw(zarr, tmp_path / "h5j.zarr", np.concatenate([ref, signal]),
                     {"bits": 12, "channel_kinds": ["reference", "signal", "signal", "signal"]})
    u8 = _write_raw(zarr, tmp_path / "u8.zarr", (signal >> 4).astype(np.uint8), {"bits": 8, "raw_u8_shift": 4})
    win = RawDisplay("linear", 0.0, 2000.0)

    meta = zr.get_volume_meta(h5j, dataset="h5j")
    assert meta["channel_kinds"] == ["reference", "signal", "signal", "signal"]
    assert meta["raw_units"]["scale"] == 1.0 and zr.get_volume_meta(u8, "x")["raw_units"]["scale"] == 16.0

    # RGB = the 3 signal channels (1..3 here), so h5j "All" == converted "All".
    assert zr.slice_to_png(str(h5j), "raw", "all", "z", 3, win) == zr.slice_to_png(str(u8), "raw", "all", "z", 3, win)
    assert zr.mip_to_png(str(h5j), "raw", "all", win) == zr.mip_to_png(str(u8), "raw", "all", win)
    assert zr.slice_to_png(str(h5j), "raw", "2", "y", 5, win) == zr.slice_to_png(str(u8), "raw", "1", "y", 5, win)
    a = zr.volume_to_bytes(str(h5j), "raw", "all", 64, win)
    b = zr.volume_to_bytes(str(u8), "raw", "all", 64, win)
    assert a.data == b.data and a.components == 3
    # The reference channel stays viewable on its own.
    assert zr.mip_to_png(str(h5j), "raw", "0", win) != zr.mip_to_png(str(h5j), "raw", "1", win)


# ------------------------------------------------------------------ real decode (webdev + downloads/)

PAIR_STEM = "SS01555-20140725_19_B2-f-20x-ventral_nerve_cord-Split_GAL4-unaligned"
PAIR_H5J = REPO / "downloads" / "Split-GAL4 Omnibus Broad" / "SS01555" / (
    "SS01555-20140725_19_B2-f-20x-ventral_nerve_cord-Split_GAL4-unaligned_stack.h5j")
PAIR_ZARR = REPO / "datasets" / "flylight" / "mcfo20x_elife_2k" / "test" / f"{PAIR_STEM}.zarr"


@pytest.mark.data
@pytest.mark.slow
def test_decode_matches_convert(tmp_path, monkeypatch):
    """ensure_decoded keeps all 4 channels; signal == flylight_mcfo read_h5j; min(>>4, 255) == the converted zarr."""
    pytest.importorskip("av")
    pytest.importorskip("h5py")
    zarr = _zarr3()
    if not PAIR_H5J.is_file() or not PAIR_ZARR.is_dir():
        pytest.skip(f"needs {PAIR_H5J.name} in downloads/ and its mcfo20x_elife_2k zarr")
    from services import h5j_source

    monkeypatch.setattr(h5j_source, "H5J_CACHE_DIR", tmp_path / "cache")
    dest = h5j_source.ensure_decoded(PAIR_H5J)
    g = zarr.open_group(str(dest), mode="r")
    cache = g["volumes/raw"][:]
    assert cache.dtype == np.uint16 and cache.shape[0] == 4
    assert g.attrs["channel_kinds"] == ["signal", "signal", "signal", "reference"]
    assert g.attrs["source_channels"][3] == "Channel_3" and g.attrs["bits"] == 12
    assert g.attrs["voxel_size_um"] == [0.52, 0.52, 1.0]
    assert int(cache.max()) <= 4095

    sys.path.insert(0, str(REPO / "flylight-mcfo" / "src"))
    try:
        from flylight_mcfo.h5j import read_h5j
    finally:
        sys.path.pop(0)
    signal, kinds, _, _ = read_h5j(PAIR_H5J)
    assert np.array_equal(cache[:3], signal)

    converted = zarr.open_group(str(PAIR_ZARR), mode="r")["volumes/raw"][:]
    assert np.array_equal(np.minimum(cache[:3] >> 4, 255).astype(np.uint8), converted)

    # Second open reuses the cache.
    stamp = (dest / "zarr.json").stat().st_mtime_ns
    assert h5j_source.ensure_decoded(PAIR_H5J) == dest
    assert (dest / "zarr.json").stat().st_mtime_ns == stamp
