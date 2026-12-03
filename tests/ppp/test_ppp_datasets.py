"""sbatch/ppp/ppp_datasets.py: dataset names and sample IDs per PPP split."""
import pytest


@pytest.fixture
def pd(load_script):
    return load_script("sbatch/ppp/ppp_datasets.py")


def cfg(**data):
    return {"data": data}


def test_legacy_config_is_completely(pd):
    assert pd.datasets_for_split({}, "train") == ["completely"]
    assert pd.datasets_for_split(cfg(), "test") == ["completely"]


def test_train_merges_val_and_extra_val(pd):
    c = cfg(train_datasets=["a", "b"], val_datasets=["b", "c"], extra_val_datasets=["d", "a"])
    assert pd.datasets_for_split(c, "train") == ["a", "b", "c", "d"]
    assert pd.datasets_for_split(c, "val") == ["b", "c"]
    assert pd.datasets_for_split(c, "test") == ["a", "b"]  # no test_datasets -> train


def test_train_without_val_uses_train(pd):
    assert pd.datasets_for_split(cfg(train_datasets=["a"]), "train") == ["a"]


@pytest.mark.parametrize("raw, expected", [
    ("a+b, c,,", ["a", "b", "c"]),
    ("", None),
    (None, None),
    ("+", None),
])
def test_parse_datasets_override(pd, raw, expected):
    assert pd.parse_datasets_override(raw) == expected


@pytest.fixture
def root(datasets_tree, tmp_path):
    return datasets_tree({
        "fisbe/a/test": ["s2", "s1"],
        "fisbe/a/train": ["t1"],
        "synthetic/b/test": ["s3"],
    })


def test_list_samples(pd, root):
    c = cfg(train_datasets=["a", "b"], datasets_root=str(root))
    assert pd.list_samples(c, "test") == ["a/s1", "a/s2", "b/s3"]
    assert pd.list_samples(c, "train") == ["a/t1"]           # b has no train dir: skipped
    assert pd.list_samples(c, "test", datasets="b") == ["b/s3"]
    assert pd.list_samples(c, "test", datasets="a+missing") == ["a/s1", "a/s2"]  # unknown name: skipped


def test_list_samples_max_test_samples(pd, root):
    c = cfg(train_datasets=["a", "b"], max_test_samples=2)
    assert pd.list_samples(c, "test", root=str(root)) == ["a/s1", "a/s2"]
    assert pd.list_samples(c, "val", root=str(root)) == []  # cap applies to test only


def test_list_samples_legacy_fisbe_root(pd, root):
    """A pre-2026-12-01 config's fisbe_root=<repo>/fisbe resolves under the sibling datasets/."""
    c = cfg(train_datasets=["b"], fisbe_root=str(root.parent / "fisbe"))
    assert pd.list_samples(c, "test") == ["b/s3"]


def test_main_list_samples(pd, root, tmp_path, capsys, monkeypatch):
    toml = tmp_path / "c.toml"
    toml.write_text('[data]\ntrain_datasets = ["a", "b"]\n')
    monkeypatch.setattr(pd, "resolve_path", lambda name: name)
    assert pd.main(["x", "--split", "test", "--list-samples", "--datasets-root", str(root), str(toml)]) == 0
    assert capsys.readouterr().out.split() == ["a/s1", "a/s2", "b/s3"]
