#!/bin/bash

# Analyse a run's images with PyBDSF, as a SLURM job array whose tasks share out the images.
#
#   sbatch --job-name=analysis-<run> --export=ALL,RUN=<run> diffracc/slurm/3-slurm-analysis.sh
#
# RUN is the run to analyse (paths.run_dir), or dr2 for the DR2 cutouts. The job name names the logs, as
# <name>_<arrayjobid>_<taskindex>.out, so give each run its own.

#SBATCH --job-name=analysis
#SBATCH --output=/share/nas2_3/lgreen/logs/%x_%A_%a.out
#SBATCH --constraint=A100
#SBATCH --time=1-23
#SBATCH --no-requeue
#SBATCH --array=0-10
#SBATCH --chdir=/share/nas2_3/lgreen/mphys-rlf
#SBATCH --cpus-per-task=16
#SBATCH --exclude=compute-0-9,compute-0-1,compute-0-2

set -euo pipefail

if [ -z "${RUN:-}" ]; then
    echo "ERROR: RUN is not set: pass --export=ALL,RUN=<run> to sbatch (dr2 for the DR2 cutouts)." >&2
    exit 1
fi

echo ">>>analysing ${RUN}: task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} on $(hostname)"

echo ">>>activating venv"
source /share/nas2_3/lgreen/mphys-rlf/.venv/bin/activate

export N_CPUS=$SLURM_CPUS_PER_TASK
# HDF5's default file locking can block indefinitely on NFS, where the workspace lives
export HDF5_USE_FILE_LOCKING='FALSE'

echo ">>>starting program"
python -m diffracc.analysis.run_analysis "${RUN}"
