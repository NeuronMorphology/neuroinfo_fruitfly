# tests/

The repo-level pytest suite. There is one subdirectory per first-party component. Tests are small
and run on the CPU in seconds against tiny synthetic inputs under `tmp_path`. Tests that need
another env, a GPU or the real `datasets/` tree skip themselves when that is missing. Config is in
`pytest.ini` at the repo root (`testpaths = tests`, importlib import mode, markers).

## Layout

| dir | code under test | runs fully in |
|---|---|---|
| `synthetic/` | `synthetic/simple_tubes/` (names, splits, symlink skeleton) | host `basic` env |
| `datasets/` | `sbatch/datasets.sh` (`dataset_dir`); `test_real_catalog.py` (`@data`) checks the real `datasets/` names | host `basic` env |
| `web_server/` | `web/server/services/` (`sample_list` discovery, `ttl_cache`; prediction-set picker discovery in `test_prediction_sets.py`, which needs zarr 3 and skips in `basic`). These modules need no fastapi | host `basic` env, `webdev` (all) |
| `nnunet/` | `nnunet_work_folder/` (`fisbe_to_nnunet` region labels and case conversion, `decode_instances`) | host `basic` env, `evaluate`, `nnssl` |
| `biapy/` | `biapy_work_folder/biapy_prep_utils.py` | host `basic` env, `BiaPy_env` |
| `nnssl/` | `nnssl_work_folder/` converters (import smoke) and helpers (`b2nd_to_float16`, `mae_recon_check`); the nnssl fork patches (3-channel reading, float16 storage, float32 loader batches) | `nnssl` only (skipped elsewhere) |
| `ppp/` | `sbatch/ppp/` helpers (`ppp_config_path`, `ppp_datasets`), the dataset resolver `flylight/dataset_paths.py`; `test_run_ppp_datasets.py` (run_ppp list mode on `datasets/`) needs `ppp` | host `basic` env, `ppp` |
| `test_gpu_smoke.py` | CUDA visible inside the container (`@gpu`) | any GPU env (e.g. `ppp`) on a GPU node |
| `fixtures/` | small static input files (e.g. a legacy `sample_list_per_split.txt`) | n/a |

Shared fixtures live in `tests/conftest.py`:

- `repo_root`: the repo root as a `Path`.
- `load_script("nnunet_work_folder/decode_instances.py")`: imports a script that is not part of a
  package, by file path. The script's directory is put on `sys.path` for the test, so sibling
  imports work.
- `datasets_tree({"fisbe/completely/train": ["a"], ...})`: builds empty `<name>.zarr/` dirs under
  `tmp_path/datasets`.
- `tiny_fisbe_zarr(path)`: writes a small FISBe-style zarr v2 (`volumes/raw`, `gt_instances`,
  `gt_numinst`). Its instances are isolated, touching and overlapping.

## Running

CPU tests use the host `basic` conda env (pytest 9, numpy, zarr 2, scipy, scikit-image, tifffile),
from the repo root:

```bash
PY=/scratch/wmz2007/miniforge3/envs/basic/bin/python
$PY -m pytest                       # everything; gpu / env-specific tests are reported as skipped
$PY -m pytest tests/nnunet -q       # one component
$PY -m pytest -m "not data"         # skip the checks on the real datasets/ tree
$PY -m pytest -m data               # only those checks
```

To run inside a project overlay, or on a GPU node, use the SLURM runner. Submit it from the repo
root; logs go to `sbatch/tests/logs/`. That dir is untracked, and SLURM drops the log when it is
missing, so run `mkdir -p sbatch/tests/logs` once in a fresh clone:

```bash
sbatch sbatch/tests/pytest_sbatch.sh                                   # all, host basic env
ENV=webdev TESTS=tests/web_server sbatch sbatch/tests/pytest_sbatch.sh
ENV=nnssl  TESTS=tests/nnssl      sbatch sbatch/tests/pytest_sbatch.sh
ENV=ppp PYTEST_ARGS="-m gpu" sbatch --partition=l40s_public --gres=gpu:1 sbatch/tests/pytest_sbatch.sh
```

`ENV` is an overlay name in `env/` (`ppp`, `BiaPy_env`, `evaluate`, `nnssl`, `mcfo`,
`webdev`) or `basic`. The overlay is mounted `:ro`. If the env has no pytest, the job exits with
code 2 and a hint. It never installs anything itself.

pytest is installed in the host `basic` env, `nnssl`, `ppp` (8.4, Python 3.9) and `webdev` (all
checked 2026-12-01). The other overlays were not checked. pytest exit code 5 means no tests were
collected, for example `ENV=ppp TESTS=tests/biapy`: the biapy tests need Python 3.10 or later, so
they skip themselves in that env.

## Markers

- `gpu`: needs CUDA. Skipped unless torch sees a device. torch is imported only when a gpu test was
  collected.
- `data`: reads the real `datasets/` (read-only, cheap). Skipped when `datasets/{fisbe,synthetic,flylight}` is absent.
- `slow`: takes more than about 10 s. Deselect with `-m "not slow"`.

`--strict-markers` is on, so a new marker must first be added to `pytest.ini`.

## Writing tests

- Put a test in the subdirectory of the component it covers. Add a new subdirectory when a new
  component gets tests. No `__init__.py` is needed, and file names may repeat across subdirectories.
- Write only under `tmp_path`, never under `datasets/`, `fisbe/`, `metrics/` or `env/`. `@data`
  tests must stay read-only and must not walk large trees.
- Guard env-specific imports with `pytest.importorskip("nnssl")` (or another module). That way one
  suite runs in every env.
- Keep inputs tiny and synthetic. Static files go in `fixtures/` (keep them small; they are tracked by git).
- Don't change submodule code (`PatchPerPix-novabro`, `BiaPy-novabro`, `nnssl-novabro`,
  `flylight-mcfo`) for a test. Their own suites live in those repos.

## Older checks outside this suite

- `sbatch/ppp/tools/test_*.py`: hand-run PPP equivalence and timing checks, mostly GPU, run inside the
  ppp container (some have a `*_sbatch.sh` wrapper). They stay where their wrappers expect them.
- `evaluate-instance-segmentation/tests/`: that repo's own unittest suite. Run it from that dir in the
  `evaluate` overlay (`conda activate evalinstseg; python -m pytest tests`).
