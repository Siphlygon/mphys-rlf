#!/bin/bash

# Train several models at once, as a SLURM job array: one task per row of MODELS below, each on a whole node of its
# own, so they train independently and side by side.
#
#   sbatch diffracc/slurm/train_array.sh               train every row
#   sbatch --array=2 diffracc/slurm/train_array.sh     train only the third row
#
# To change what is trained, edit MODELS and set --array=0-N below so that N is the number of rows less one. A task
# past the last row fails at once rather than training nothing for a week.
#
# Check with:   squeue -u $USER          (array tasks show as <jobid>_<taskindex>)
# Cancel one:   scancel <jobid>_3        Cancel all:  scancel <jobid>

#SBATCH --job-name=difftrain
#SBATCH --constraint=A100
#SBATCH --time=7-23
#SBATCH --output=/share/nas2_3/lgreen/logs/train_%A_%a.out
#SBATCH --no-requeue
#SBATCH --chdir=/share/nas2_3/lgreen/mphys-rlf
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH --exclude=compute-0-6,compute-0-1,compute-0-14,compute-0-15,compute-0-17
# The %2 throttles to 2 tasks running at once. Each task takes a whole node for up to 7 days, so launching all of
# them simultaneously would monopolise that many nodes for a week. Raise/lower to taste; remove "%2" for no limit.
#SBATCH --array=0-2%2

set -euo pipefail

# ------------------------------------------------------------------------------------------------------------------
# One row per model: <model> <preset> <dataset> [resume]
#   model    the model's name, which names its folder (paths.model_dir)
#   preset   its preset, a json file in diffracc/configs/models: what the model is conditioned on and the pixel
#            transform it trains on come from the preset, and the transform's parameters from the dataset
#   dataset  the training dataset's name (paths.dataset_dir)
#   resume   continue the model's training from its last checkpoint, with the config saved in its folder (the preset
#            given is then not used)
# ------------------------------------------------------------------------------------------------------------------
MODELS=(
    "snr5_inclusive_las_tran_clean             LOFAR_asinh         snr5_peak500_inclusive_clean"
    "snr5_inclusive_las_notran_clean           LOFAR_raw_naive     snr5_peak500_inclusive_clean"
    "snr5_inclusive_las_notran_matched_clean   LOFAR_raw_matched   snr5_peak500_inclusive_clean"
)

# Fail at once on an --array range wider than MODELS, rather than wait for a node to train nothing
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${#MODELS[@]}" ]; then
    echo "ERROR: array task ${SLURM_ARRAY_TASK_ID} is out of range - only ${#MODELS[@]} models are listed." >&2
    echo "       Fix --array=0-$(( ${#MODELS[@]} - 1 )) in this script's SBATCH header." >&2
    exit 1
fi

# This task's row. Nothing from the submitting environment decides what is trained: only the row.
unset MODEL_NAME MODEL_PRESET DATASET RESUME
read -r name preset dataset mode extra <<< "${MODELS[${SLURM_ARRAY_TASK_ID}]}"
if [ -z "${dataset:-}" ] || [ -n "${extra:-}" ] || { [ -n "${mode:-}" ] && [ "${mode}" != "resume" ]; }; then
    echo "ERROR: row ${SLURM_ARRAY_TASK_ID} is not <model> <preset> <dataset> [resume]: '${MODELS[${SLURM_ARRAY_TASK_ID}]}'" >&2
    exit 1
fi
export MODEL_NAME=${name} MODEL_PRESET=${preset} DATASET=${dataset}
if [ "${mode:-}" = "resume" ]; then
    export RESUME=true
fi

echo ">>>array task ${SLURM_ARRAY_TASK_ID} of ${#MODELS[@]} on $(hostname)"
echo ">>>model=${MODEL_NAME} preset=${MODEL_PRESET} dataset=${DATASET} resume=${RESUME:-false}"

echo ">>>activating venv"
source /share/nas2_3/lgreen/mphys-rlf/.venv/bin/activate

# Check the model's folder before training. A model whose folder already exists is silently trained under another
# name (<model>_1) unless it is resumed; for a week-long job it is better to fail now.
MODEL_DIR=$(python -c 'import sys; from diffracc.utils import paths; print(paths.model_dir(sys.argv[1]))' "${MODEL_NAME}")
if [ "${RESUME:-}" = "true" ]; then
    if [ ! -d "${MODEL_DIR}" ]; then
        echo "ERROR: the row says resume, but ${MODEL_DIR} does not exist - nothing to resume from." >&2
        exit 1
    fi
    echo ">>>resuming the model in ${MODEL_DIR}"
elif [ -d "${MODEL_DIR}" ]; then
    echo "ERROR: ${MODEL_DIR} already exists, and the row doesn't say resume." >&2
    echo "       Training would silently rename this model to ${MODEL_NAME}_1 and train there instead." >&2
    echo "       Pick a new name, move the existing folder away, or add resume to the row to continue it." >&2
    exit 1
fi

# Data-loading worker processes per rank. The default of 1 starves the GPU; with --cpus-per-task=16 there is ample
# headroom for 4 per rank across the 2 ranks (plus their validation loaders).
export DATALOADER_WORKERS=4

# Derived per task rather than hardcoded: two array tasks sharing a node would otherwise both bind the same port and
# one would fail to start. --exclusive makes that impossible today, but this stays correct if it is ever removed.
export MASTER_PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
# HDF5's default file locking can block indefinitely on NFS, where the workspace lives
export HDF5_USE_FILE_LOCKING='FALSE'
export WANDB_API_PATH="/share/nas2_3/lgreen/mphys-rlf/.wandb_api_key"

## https://github.com/pytorch/examples/blob/main/distributed/ddp-tutorial-series/multinode.py ##
nodes=($(scontrol show hostnames $SLURM_JOB_NODELIST))
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

echo Node IP: $head_node_ip
echo Master port: $MASTER_PORT
export LOGLEVEL=INFO
export NCCL_SOCKET_IFNAME=em1
export GLOO_SOCKET_IFNAME=em1

echo ">>>starting program via torchrun"
srun torchrun \
    --nnodes 1 \
    --nproc_per_node 2 \
    --rdzv_id $SLURM_JOB_ID \
    --rdzv_backend c10d \
    --rdzv_endpoint $head_node_ip:$MASTER_PORT \
    -m diffracc.training.train
