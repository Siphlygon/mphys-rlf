#!/bin/bash

# Build and plot the radio luminosity function of the DR2 resolved sources, corrected by a run's completeness, into
# the run's RLF folder (paths.rlf_dir).
#
#   sbatch --job-name=rlf-<run> --export=ALL,RUN=<run> diffracc/slurm/6-slurm-rlf.sh
#
# RUN is the run whose completeness corrects the sources (paths.run_dir); it must have been estimated
# (5-slurm-completeness.sh). KIND, flux unless given (--export=ALL,RUN=<run>,KIND=size), is the kind of completeness
# used. The job name names the log, so give each run its own.

#SBATCH --job-name=rlf
#SBATCH --output=/share/nas2_3/lgreen/logs/%x_%j.out
#SBATCH --constraint=A100
#SBATCH --time=1-23
#SBATCH --no-requeue
#SBATCH --chdir=/share/nas2_3/lgreen/mphys-rlf
#SBATCH --cpus-per-task=16
#SBATCH --exclude=compute-0-9,compute-0-1,compute-0-2

set -euo pipefail

if [ -z "${RUN:-}" ]; then
    echo "ERROR: RUN is not set: pass --export=ALL,RUN=<run> to sbatch." >&2
    exit 1
fi
KIND=${KIND:-flux}

echo ">>>building the RLF of ${RUN} (${KIND} completeness) on $(hostname)"

echo ">>>activating venv"
source /share/nas2_3/lgreen/mphys-rlf/.venv/bin/activate

export N_CPUS=$SLURM_CPUS_PER_TASK
# HDF5's default file locking can block indefinitely on NFS, where the workspace lives
export HDF5_USE_FILE_LOCKING='FALSE'
# No display on a compute node: draw to files only
export MPLBACKEND=Agg

echo ">>>starting program"
python -m diffracc.scripts.generate_rlf_plots --run "${RUN}" --kind "${KIND}"
