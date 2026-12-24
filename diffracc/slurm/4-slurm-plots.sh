#!/bin/bash

# Draw a run's plots into its plots folder (paths.run_plots_dir): its flux histograms, and its peak flux against its
# PyBDSF model flux, each beside a training dataset's DR2 cutouts; its images' peak flux against the peak flux they
# were conditioned on; and its sources per bin.
#
#   sbatch --job-name=plots-<run> --export=ALL,RUN=<run>,DATASET=<dataset> diffracc/slurm/4-slurm-plots.sh
#
# RUN is the run to plot (paths.run_dir) and DATASET the training dataset whose DR2 cutouts it is compared with
# (paths.dataset_dir). The run and DR2 must both have been analysed (3-slurm-analysis.sh). A plot that fails doesn't
# stop the others, but fails the job at the end. The job name names the log, so give each run its own.

#SBATCH --job-name=plots
#SBATCH --output=/share/nas2_3/lgreen/logs/%x_%j.out
#SBATCH --constraint=A100
#SBATCH --time=1-23
#SBATCH --no-requeue
#SBATCH --chdir=/share/nas2_3/lgreen/mphys-rlf
#SBATCH --cpus-per-task=16
#SBATCH --exclude=compute-0-9,compute-0-1,compute-0-2

set -euo pipefail

if [ -z "${RUN:-}" ] || [ -z "${DATASET:-}" ]; then
    echo "ERROR: RUN and DATASET must both be set: pass --export=ALL,RUN=<run>,DATASET=<dataset> to sbatch." >&2
    exit 1
fi

echo ">>>plotting ${RUN} beside ${DATASET} on $(hostname)"

echo ">>>activating venv"
source /share/nas2_3/lgreen/mphys-rlf/.venv/bin/activate

export N_CPUS=$SLURM_CPUS_PER_TASK
# HDF5's default file locking can block indefinitely on NFS, where the workspace lives
export HDF5_USE_FILE_LOCKING='FALSE'
# No display on a compute node: draw to files only
export MPLBACKEND=Agg

# Runs one plotting module, noting a failure rather than stopping, so one broken plot doesn't cost the others
status=0
plot() {
    echo ">>>python -m $*"
    if ! python -m "$@"; then
        echo "ERROR: $1 failed" >&2
        status=1
    fi
}

plot diffracc.plotting.plot_histograms "${RUN}" --dataset "${DATASET}"
plot diffracc.plotting.model_vs_peak "${RUN}" --dataset "${DATASET}"
plot diffracc.scripts.pkflux_comp "${RUN}"
plot diffracc.plotting.samples_per_bin "${RUN}"

echo ">>>all plots finished, exit status ${status}"
exit "${status}"
