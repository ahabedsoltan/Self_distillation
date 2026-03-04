#!/bin/bash
# Launcher that submits dependent training jobs
# Usage: ./launch_deepmath_training.sh [num_jobs]
# Example: ./launch_deepmath_training.sh 10

# Number of jobs to submit (default: 10)
NUM_JOBS=${1:-15}

echo "=========================================="
echo "Submitting $NUM_JOBS chained training jobs..."
echo "=========================================="

# Submit Job 1 (no dependency)
JOB1=$(sbatch --parsable run_single_job.sh 1)
echo "Job 1 (iteration 1/$NUM_JOBS): $JOB1"

# Store all job IDs
JOBS=($JOB1)
PREV_JOB=$JOB1

# Submit remaining jobs with dependencies
for i in $(seq 2 $NUM_JOBS); do
    JOB=$(sbatch --parsable --dependency=afterany:$PREV_JOB run_single_job.sh $i)
    echo "Job $i (iteration $i/$NUM_JOBS): $JOB (waits for $PREV_JOB)"
    JOBS+=($JOB)
    PREV_JOB=$JOB
done

echo "=========================================="
echo "All $NUM_JOBS jobs submitted successfully!"
echo ""
echo -n "Job chain: "
for i in "${!JOBS[@]}"; do
    if [ $i -eq 0 ]; then
        echo -n "${JOBS[$i]}"
    else
        echo -n " → ${JOBS[$i]}"
    fi
done
echo ""
echo ""
echo "Jobs will run sequentially with 'afterany' dependency"
echo "(jobs continue even if previous job hit time limit)"
echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  watch -n 5 'squeue -u \$USER'"
echo ""
echo "View logs:"
echo "  tail -f /scratch/bbjr/abedsol1/deepmath/logs/train-${JOB1}.out"
echo "  ls -lt /scratch/bbjr/abedsol1/deepmath/logs/"
echo ""
echo "Cancel all jobs:"
echo "  scancel ${JOBS[@]}"
echo "=========================================="
