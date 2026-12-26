#!/bin/bash

# Sample a run's images from a model across the cluster, as a SLURM job array.
#
#   sbatch --job-name=sample-<run> --export=ALL,RUN=<run>,MODEL=<model> diffracc/slurm/2-slurm-sample.sh
#
# RUN is the run to sample (paths.run_dir) and MODEL the model to sample it from (paths.model_dir).
# --array=0-<nodes - 1>%<at once> changes how many nodes sample the run, and how many hold a node at once.

#SBATCH --job-name=sample
#SBATCH --output=/share/nas2_3/lgreen/logs/%x_%A_%a.out
#SBATCH --array=0-7%4
#SBATCH --time=1-23
# --requeue (not --no-requeue) so the dead-driver guard below can requeue a task off a broken node onto a healthy
# one. Safe because sampling skips the images already on disk (_existing_sample_indices).
#SBATCH --requeue
#SBATCH --chdir=/share/nas2_3/lgreen/mphys-rlf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH --exclude=compute-0-1,compute-0-2,compute-0-9,compute-0-29,compute-0-30,compute-0-31,compute-0-32,compute-0-33,compute-0-39,compute-0-40,compute-0-102

set -euo pipefail

if [ -z "${RUN:-}" ] || [ -z "${MODEL:-}" ]; then
    echo "ERROR: RUN and MODEL must both be set: pass --export=ALL,RUN=<run>,MODEL=<model> to sbatch." >&2
    exit 1
fi

# A100s per node. If this is ever wrong the run still completes, but the extra workers contend for one GPU.
GPUS_PER_NODE=2

echo ">>>node task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} of run ${RUN} (model ${MODEL}) on $(hostname)"

# Guard against a dead NVIDIA driver on this node. Without it, each worker instead crashes much later inside
# device_utils.physical_gpu_df()'s nvmlInit() with NVMLError_DriverNotLoaded - after loading the model - and this
# task's whole share of the run's images is silently lost.
#
# On failure append this node to the job's ExcNodeList and requeue, which sends the scheduler looking for a different
# node. Because each failure adds one more node to the exclusion, a requeue can never land back on the same dead node.
if ! nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader; then
    echo "ERROR: no working NVIDIA driver on ${SLURMD_NODENAME}; excluding it and requeuing task ${SLURM_ARRAY_TASK_ID}." >&2
    exc=$(scontrol show job "${SLURM_JOB_ID}" | grep -oP 'ExcNodeList=\K\S+' || true)
    [ "${exc}" = "(null)" ] && exc=""
    if scontrol update JobId="${SLURM_JOB_ID}" ExcNodeList="${exc:+${exc},}${SLURMD_NODENAME}" \
            && scontrol requeue "${SLURM_JOB_ID}"; then
        echo "       requeued off ${SLURMD_NODENAME}. Consider adding it to the static --exclude at the top too, so" >&2
        echo "       future submissions skip it from the start." >&2
    else
        echo "ERROR: could not requeue (is --requeue set?); aborting - resubmit this run once the node is fixed." >&2
    fi
    exit 1
fi

pwd;

echo ">>>activating venv"
source /share/nas2_3/lgreen/mphys-rlf/.venv/bin/activate

# HDF5's default file locking can block indefinitely on NFS, where the workspace lives
export HDF5_USE_FILE_LOCKING='FALSE'

# Workers share the node, so stop each one's BLAS/OMP from grabbing every core.
export N_CPUS=$(( SLURM_CPUS_PER_TASK / GPUS_PER_NODE ))
export OMP_NUM_THREADS=$N_CPUS
export MKL_NUM_THREADS=$N_CPUS

# Sampling gives each worker its share of the run's images by SLURM_ARRAY_TASK_ID and SLURM_ARRAY_TASK_COUNT
# (DistributedUtils). Those describe NODES here, but the unit of work is a GPU worker, so each worker below is
# launched in a subshell with both rewritten to its own global worker index out of TOTAL_WORKERS.
TOTAL_WORKERS=$(( SLURM_ARRAY_TASK_COUNT * GPUS_PER_NODE ))

pids=()
for gpu in $(seq 0 $(( GPUS_PER_NODE - 1 ))); do
    worker=$(( SLURM_ARRAY_TASK_ID * GPUS_PER_NODE + gpu ))
    echo ">>>launching worker ${worker}/${TOTAL_WORKERS} on GPU ${gpu}"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        export SLURM_ARRAY_TASK_ID=$worker
        export SLURM_ARRAY_TASK_COUNT=$TOTAL_WORKERS
        # -m, not a file path: generate_fits_files uses package-relative imports and fails as a script.
        python -m diffracc.sampling.generate_fits_files "${RUN}" --model "${MODEL}" 2>&1 \
            | sed "s/^/[gpu${gpu}] /"
        exit "${PIPESTATUS[0]}"
    ) &
    pids+=($!)
done

# Wait on every worker and propagate the first failure, rather than exiting 0 because the last one happened to
# succeed. Workers own disjoint indices, so a partial failure leaves a recoverable gap: resubmitting the run samples
# only the images it is missing (_existing_sample_indices).
status=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        status=1
    fi
done

echo ">>>all workers finished, exit status ${status}"
exit "${status}"
