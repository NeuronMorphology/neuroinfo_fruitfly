# sbatch/datasets.sh: shared dataset-path helpers. Source it from a job script (bash).
#
# Layout (see datasets/README.md):
#   datasets/<category>/<name>/{train,val,test}/*.zarr   category = fisbe | synthetic | flylight
#   datasets/derived/...                                  rebuildable tool-formatted copies
# Dataset names are unique across categories, so a bare name is enough to find a dataset.
#
#   source sbatch/datasets.sh
#   zarr_dir="$(dataset_dir himanshu_20x)/test"

DATASETS_ROOT="${DATASETS_ROOT:-${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/datasets}"
DATASET_CATEGORIES=(fisbe synthetic flylight)

# dataset_dir <name>: print the absolute dir of dataset <name>; exit status 1 (with a message) unless
# exactly one category holds it.
dataset_dir() {
  local name="$1" cat hits=()
  [[ -n "${name}" && "${name}" != */* ]] || { echo "dataset_dir: bad dataset name '${name}'" >&2; return 1; }
  for cat in "${DATASET_CATEGORIES[@]}"; do
    [[ -d "${DATASETS_ROOT}/${cat}/${name}" ]] && hits+=("${DATASETS_ROOT}/${cat}/${name}")
  done
  case ${#hits[@]} in
    1) echo "${hits[0]}" ;;
    0) local IFS=,; echo "dataset_dir: no dataset '${name}' under ${DATASETS_ROOT}/{${DATASET_CATEGORIES[*]}}" >&2; return 1 ;;
    *) echo "dataset_dir: '${name}' found in several categories: ${hits[*]}" >&2; return 1 ;;
  esac
}
