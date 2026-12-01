"""Read-only checks on the real datasets/ tree (only lists the three category dirs, no tree walks)."""
import os
import shutil
import subprocess
from collections import Counter

import pytest

pytestmark = pytest.mark.data

CATEGORIES = ("fisbe", "synthetic", "flylight")


def real_datasets(repo_root):
    """(category, name) for every dataset dir under datasets/<category>/."""
    found = []
    for cat in CATEGORIES:
        cat_dir = repo_root / "datasets" / cat
        if not cat_dir.is_dir():
            continue
        for entry in sorted(os.scandir(cat_dir), key=lambda e: e.name):
            if not entry.name.startswith(".") and entry.is_dir():
                found.append((cat, entry.name))
    return found


def test_dataset_names_unique_across_categories(repo_root):
    counts = Counter(name for _, name in real_datasets(repo_root))
    dups = sorted(name for name, n in counts.items() if n > 1)
    assert not dups, f"dataset names in more than one category: {dups}"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_dataset_dir_resolves_each_dataset(repo_root):
    root = repo_root / "datasets"
    for cat, name in real_datasets(repo_root):
        r = subprocess.run(
            ["bash", "-c", 'source sbatch/datasets.sh && dataset_dir "$1"', "_", name],
            cwd=repo_root, env={**os.environ, "DATASETS_ROOT": str(root)},
            capture_output=True, text=True, timeout=30,
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == f"{root}/{cat}/{name}"
