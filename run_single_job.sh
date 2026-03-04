#!/bin/bash
#SBATCH --account=bbjr-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --tasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:58:00
#SBATCH --job-name=deepmath-qwen
#SBATCH --output=/scratch/bbjr/abedsol1/deepmath/logs/train-%j.out
#SBATCH --error=/scratch/bbjr/abedsol1/deepmath/logs/train-%j.err

# Get iteration counter from argument
ITERATION=${1:-1}

# Create log directory
mkdir -p /scratch/bbjr/abedsol1/deepmath/logs

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Iteration: $ITERATION"
echo "Started at: $(date)"
echo "Running on: $(hostname)"
echo "=========================================="

# Use absolute python path — avoids slow conda activate on NFS
PYTHON=/u/abedsol1/.conda/envs/distillation/bin/python
export WANDB_API_KEY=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
export WANDB_PROJECT=self-distillation-sft-new

# Navigate to directory
cd /u/abedsol1/rsnew/Self-Distillation

# Run training
echo "Starting training (iteration $ITERATION)..."
if [ $ITERATION -eq 1 ]; then
    # First iteration: no resume flag
    echo "First iteration - starting from scratch"
    VLLM_LOGGING_LEVEL=WARNING $PYTHON -m accelerate.commands.launch --num_processes 4 main.py \
        --dataset deepmath \
        --num_train_epochs 5 \
        --learning_rate 2e-5 \
        --num_prompts_per_batch 4 \
        --model_name "Qwen/Qwen3-1.7B-Base" \
        --alpha 1.0 \
        --kl_top_ratio 1.0 \
        --student_model_path /scratch/bbjr/abedsol1/distill/SFT_deepmath_qwen32B/deepmath_qwen32b_completions_part1/Qwen3-1.7B-Base/base/lr1e-4/checkpoint-1200 \
        --dataset_path /scratch/bbjr/abedsol1/distill/deepmath_qwen32b_completions_part2_10K.jsonl
else
    # Subsequent iterations: include resume flag
    echo "Iteration $ITERATION - resuming from checkpoint"
    VLLM_LOGGING_LEVEL=WARNING $PYTHON -m accelerate.commands.launch --num_processes 4 main.py \
        --dataset deepmath \
        --num_train_epochs 5 \
        --learning_rate 2e-5 \
        --num_prompts_per_batch 4 \
        --model_name "Qwen/Qwen3-1.7B-Base" \
        --alpha 1.0 \
        --kl_top_ratio 1.0 \
        --student_model_path /scratch/bbjr/abedsol1/distill/SFT_deepmath_qwen32B/deepmath_qwen32b_completions_part1/Qwen3-1.7B-Base/base/lr1e-4/checkpoint-1200 \
        --dataset_path /scratch/bbjr/abedsol1/distill/deepmath_qwen32b_completions_part2_10K.jsonl \
        --resume_from_checkpoint
fi

# Check exit code
TRAINING_EXIT_CODE=$?

if [ $TRAINING_EXIT_CODE -eq 0 ]; then
    echo "=========================================="
    echo "Completed iteration $ITERATION successfully"
    echo "Finished at: $(date)"
    echo "=========================================="
else
    echo "=========================================="
    echo "Training failed at iteration $ITERATION"
    echo "Exit code: $TRAINING_EXIT_CODE"
    echo "Check logs for errors"
    echo "=========================================="
    exit $TRAINING_EXIT_CODE
fi


        # --student_model_path /scratch/bbjr/abedsol1/distill/SFT_deepmath_qwen32B/deepmath_qwen32b_completions_part1/Qwen3-1.7B-Base/base/lr1e-4/checkpoint-1200 \