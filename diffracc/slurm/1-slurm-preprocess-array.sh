#!/bin/bash

# Build several training datasets at once, as a SLURM job array: one task per name in DATASETS below.
#
#   sbatch diffracc/slurm/1-slurm-preprocess-array.sh               build every dataset listed
#   sbatch --array=1 diffracc/slurm/1-slurm-preprocess-array.sh     build only the second
#
# A dataset's cuts are its preprocessing settings, frozen into its folder (paths.dataset_dir) on its first build. A
# dataset whose folder already holds a preprocessing.toml is built with those cuts; any other freezes
# diffracc/configs/preprocessing.toml as it stands when its task starts. To build new datasets with different cuts in
# one array, give each its own folder and preprocessing.toml first: a copy of diffracc/configs/preprocessing.toml,
# edited.
#
# A dataset that is already built is not rebuilt: its task fails, naming the file to delete to rebuild it.
#
# To change what is built, edit DATASETS and set --array=0-N below so that N is the number of names less one. A task
# past the last name fails at once.
#
# Check with:   squeue -u $USER          (array tasks show as <jobid>_<taskindex>)
# Cancel one:   scancel <jobid>_3        Cancel all:  scancel <jobid>

#SBATCH --job-name=preproc
#SBATCH --time=1-23
#SBATCH --output=/share/nas2_3/lgreen/logs/preproc_%A_%a.out
#SBATCH --no-requeue
#SBATCH --chdir=/share/nas2_3/lgreen/mphys-rlf
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-1
#SBATCH --exclude=compute-0-9,compute-0-1,compute-0-2

set -euo pipefail

# One dataset name per row (paths.dataset_dir)
DATASETS=(
    "snr5_peak500_inclusive_clean"
    "snr5_peak500_inclusive_dirty"     # needs its own preprocessing.toml with drop_foreign_contaminated = false
)

if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "ERROR: DATASETS is empty: list at least one dataset name." >&2
    exit 1
fi
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${#DATASETS[@]}" ]; then
    echo "ERROR: array task ${SLURM_ARRAY_TASK_ID} is out of range: only ${#DATASETS[@]} datasets are listed." >&2
    echo "       Set --array=0-$(( ${#DATASETS[@]} - 1 )) in this script's SBATCH header." >&2
    exit 1
fi

read -r DATASET extra <<< "${DATASETS[${SLURM_ARRAY_TASK_ID}]}"
if [ -z "${DATASET:-}" ] || [ -n "${extra:-}" ]; then
    echo "ERROR: row ${SLURM_ARRAY_TASK_ID} must be one dataset name, got '${DATASETS[${SLURM_ARRAY_TASK_ID}]}'." >&2
    exit 1
fi

pwd
echo ">>>array task ${SLURM_ARRAY_TASK_ID} of ${#DATASETS[@]} on $(hostname)"
echo ">>>dataset: ${DATASET}"

echo ">>>activating venv"
source /share/nas2_3/lgreen/mphys-rlf/.venv/bin/activate

DATASET_H5=$(python -c 'import sys; from diffracc.utils import paths; print(paths.dataset_h5(sys.argv[1]))' "${DATASET}")
if [ -e "${DATASET_H5}" ]; then
    echo "ERROR: ${DATASET} is already built. Delete ${DATASET_H5} to rebuild it." >&2
    exit 1
fi

echo ">>>starting program"
export HDF5_USE_FILE_LOCKING='FALSE'
python -m diffracc.data.apply_preprocessing --dataset "${DATASET}"
