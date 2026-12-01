"""nnunet_work_folder/decode_instances.py: region probabilities -> instance labels."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("zarr")


@pytest.fixture
def dec(load_script):
    return load_script("nnunet_work_folder/decode_instances.py")


def bar(contact_x=None):
    """p = [p_neuron, p_contact, p_overlap]; one fg bar (3x3 cross-section, x=1..20)."""
    p = np.zeros((3, 6, 7, 24), np.float32)
    p[0, 2:5, 2:5, 1:21] = 0.9
    if contact_x is not None:
        p[1, 2:5, 2:5, contact_x] = 0.9
    return p


def test_cc_separates_blobs(dec):
    p = np.zeros((3, 4, 4, 14), np.float32)
    p[0, 1:3, 1:3, 1:3] = 0.9
    p[0, 1:3, 1:3, 10:12] = 0.9
    out = dec.decode(p, "cc")
    assert out.dtype == np.uint32
    assert set(np.unique(out)) == {0, 1, 2}


def test_cc_is_26_connected(dec):
    p = np.zeros((3, 3, 3, 3), np.float32)
    p[0, 0, 0, 0] = p[0, 1, 1, 1] = 0.9  # corner-touching voxels
    assert set(np.unique(dec.decode(p, "cc"))) == {0, 1}


def test_contact_splits_bar_into_two(dec):
    p = bar(contact_x=slice(10, 12))  # cores x=1..9 and x=12..20, 81 voxels each
    out = dec.decode(p, "contact", min_core=20)
    fg = p[0] > 0.5
    assert (out[~fg] == 0).all()
    assert (out[fg] > 0).all()                 # contact voxels are flooded too
    assert set(np.unique(out[fg])) == {1, 2}
    assert out[3, 3, 1] != out[3, 3, 20]


def test_contact_drops_small_core(dec):
    p = bar(contact_x=slice(17, 19))  # right core x=19..20 = 18 voxels < min_core
    out = dec.decode(p, "contact", min_core=20)
    assert set(np.unique(out[p[0] > 0.5])) == {1}


def test_contact_without_contact_is_one_instance(dec):
    out = dec.decode(bar(), "contact")
    assert set(np.unique(out)) == {0, 1}
