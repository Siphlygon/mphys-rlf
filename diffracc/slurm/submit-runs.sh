#!/bin/bash

# Submit the post-training stages of several runs at once, each stage waiting for the stage it needs. Run it from the
# repository on a login node: it is a submitter, not a batch script.
#
#   ./diffracc/slurm/submit-runs.sh [FIRST [LAST]]
#
# Each row of RUNS below is one run: its name, the model it is sampled from, and the training dataset its plots are
# compared with. For every run it submits the stages from FIRST to LAST, by default all of them:
#
#   sample -> analysis -> plots
#                      -> completeness -> rlf
#
# A stage waits for the stage it needs to finish successfully (afterok). If that stage fails, the stages waiting on it
# are cancelled (--kill-on-invalid-dep=yes), and the other runs carry on. Stages before FIRST are not submitted, so the
# first stages submitted start at once, on what is already on disk: e.g. `./submit-runs.sh plots` redraws every run's
# plots and redoes its completeness and RLF, and `./submit-runs.sh sample analysis` samples and analyses only.
#
# Each stage is its own script, N-slurm-<stage>.sh, which can also be submitted alone; this only chains them. Each job
# is named <stage>-<run>, which names its log. The plots compare each run with DR2, so analyse DR2 once beforehand:
#   sbatch --job-name=analysis-dr2 --export=ALL,RUN=dr2 diffracc/slurm/3-slurm-analysis.sh

set -euo pipefail

# One row per run: <run> <model> <dataset>, e.g.
#   "snr5_inclusive_las_notran_loguniform  snr5_inclusive_las_notran  snr5_peak500_inclusive_clean"
RUNS=(
)

# The stages in order, the script that runs each, and the stage each one needs first
STAGES=(sample analysis plots completeness rlf)
declare -A SCRIPT=([sample]=2-slurm-sample.sh [analysis]=3-slurm-analysis.sh [plots]=4-slurm-plots.sh
                   [completeness]=5-slurm-completeness.sh [rlf]=6-slurm-rlf.sh)
declare -A NEEDS=([sample]="" [analysis]=sample [plots]=analysis [completeness]=analysis [rlf]=completeness)

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# The position of a stage in STAGES, or an error naming the stages there are
stage_index() {
    local i
    for i in "${!STAGES[@]}"; do
        if [ "${STAGES[$i]}" = "$1" ]; then
            echo "$i"
            return
        fi
    done
    echo "ERROR: no stage '$1'; the stages are: ${STAGES[*]}" >&2
    exit 1
}

FIRST=$(stage_index "${1:-${STAGES[0]}}")
LAST=$(stage_index "${2:-${STAGES[${#STAGES[@]} - 1]}}")
if [ "${FIRST}" -gt "${LAST}" ]; then
    echo "ERROR: the first stage, ${STAGES[$FIRST]}, comes after the last, ${STAGES[$LAST]}" >&2
    exit 1
fi
if [ "${#RUNS[@]}" -eq 0 ]; then
    echo "ERROR: no runs to submit: add one row per run, <run> <model> <dataset>, to RUNS in $0" >&2
    exit 1
fi

# Check every row before submitting anything, so a bad row can't leave the runs half submitted
for row in "${RUNS[@]}"; do
    read -r run model dataset extra <<< "${row}"
    if [ -z "${dataset:-}" ] || [ -n "${extra:-}" ]; then
        echo "ERROR: '${row}' is not a row of three names, <run> <model> <dataset>" >&2
        exit 1
    fi
done

for row in "${RUNS[@]}"; do
    read -r run model dataset <<< "${row}"
    unset JOB
    declare -A JOB=()
    echo ">>>${run} (model ${model}, dataset ${dataset})"
    for stage in "${STAGES[@]:FIRST:LAST - FIRST + 1}"; do
        # Wait for the stage this one needs, if it was submitted here; otherwise what it needs is already on disk
        need=${NEEDS[$stage]}
        dependency=()
        after=""
        if [ -n "${need}" ] && [ -n "${JOB[$need]:-}" ]; then
            dependency=(--dependency="afterok:${JOB[$need]}" --kill-on-invalid-dep=yes)
            after=", after ${need} (job ${JOB[$need]})"
        fi
        # ${dependency[@]+...}: an empty array is unbound to set -u in older bash
        jid=$(sbatch --parsable --job-name="${stage}-${run}" ${dependency[@]+"${dependency[@]}"} \
                     --export=ALL,RUN="${run}",MODEL="${model}",DATASET="${dataset}" "${SCRIPT_DIR}/${SCRIPT[$stage]}")
        JOB[$stage]=${jid%%;*}
        echo "    ${stage}: job ${JOB[$stage]}${after}"
    done
done

echo ">>>check with: squeue -u \$USER        cancel one run's stage with: scancel <job>"
