"""sbatch/datasets.sh: ``dataset_dir <name>`` resolves a bare dataset name to its category dir."""
import os
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def dataset_dir(repo_root, name, **env):
    """Run ``dataset_dir name`` from a fresh bash; returns the CompletedProcess."""
    full_env = {k: v for k, v in os.environ.items() if k not in ("DATASETS_ROOT", "REPO_ROOT")}
    full_env.update(env)
    return subprocess.run(
        ["bash", "-c", 'source sbatch/datasets.sh && dataset_dir "$1"', "_", name],
        cwd=repo_root, env=full_env, capture_output=True, text=True, timeout=30,
    )


@pytest.fixture
def root(datasets_tree):
    return datasets_tree({
        "fisbe/completely/train": ["a"],
        "synthetic/simple_v2/test": ["b"],
        "synthetic/dup": [],
        "flylight/dup": [],
        "derived/nnUNet_x": [],
    })


def test_unique_name_resolves(repo_root, root):
    r = dataset_dir(repo_root, "simple_v2", DATASETS_ROOT=str(root))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"{root}/synthetic/simple_v2"


def test_missing_name_fails(repo_root, root):
    r = dataset_dir(repo_root, "nope", DATASETS_ROOT=str(root))
    assert r.returncode == 1
    assert "no dataset 'nope'" in r.stderr


def test_derived_is_not_searched(repo_root, root):
    assert dataset_dir(repo_root, "nnUNet_x", DATASETS_ROOT=str(root)).returncode == 1


def test_name_in_two_categories_fails(repo_root, root):
    r = dataset_dir(repo_root, "dup", DATASETS_ROOT=str(root))
    assert r.returncode == 1
    assert "several categories" in r.stderr


@pytest.mark.parametrize("name", ["", "fisbe/completely"])
def test_bad_name_fails(repo_root, root, name):
    r = dataset_dir(repo_root, name, DATASETS_ROOT=str(root))
    assert r.returncode == 1
    assert "bad dataset name" in r.stderr


def test_root_defaults_to_repo_root_datasets(repo_root, root):
    r = dataset_dir(repo_root, "completely", REPO_ROOT=str(root.parent))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"{root}/fisbe/completely"
