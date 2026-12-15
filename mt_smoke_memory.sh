#!/bin/bash
#SBATCH --job-name=mt-sft-memory
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:20:00
#SBATCH --environment=apertus15
#SBATCH --output=mt-sft-memory-%j.log

# Peak GPU memory of full SFT of Apertus 1.5 8B (ZeRO-3 without zero.Init, 4 GPUs, one sequence per GPU, gradient checkpointing) on
# rows that fill max_length. Usage, from the repository root:
#   sbatch mt_smoke_memory.sh <rows.parquet> "8192 16384 16384:liger"
set -euo pipefail
ROWS=${1:?rows parquet}
RUNS=${2:-"8192 16384 16384:liger"}
VENV=${VENV:-$SCRATCH/venvs/apertus15-train}
MODEL=${MODEL:-$SCRATCH/hf/hub/models--swiss-ai--Apertus-v1.5-8B-SFT/snapshots/7249aa827c177f6a23d839cad3e14d5b42ec0223}
cd "${SLURM_SUBMIT_DIR:?}"
for run in $RUNS; do
    length=${run%%:*}
    liger=false
    [[ $run == *:liger ]] && liger=true
    echo "=== max_length=$length liger=$liger"
    "$VENV/bin/accelerate" launch --config_file configs/zero3_apertus15.yaml sft_train.py --config configs/sft_mt.yaml \
        --model_name_or_path "$MODEL" --attn_implementation sdpa --padding_free false \
        --train_files "$ROWS" --validation_file "" --eval_strategy no --eval_on_start false --save_strategy no \
        --max_length "$length" --max_steps 6 --gradient_accumulation_steps 1 --logging_steps 1 \
        --use_liger_kernel "$liger" --log_memory true --dataset_num_proc 4 \
        --output_dir "$SCRATCH/mt-smoke/memory-$SLURM_JOB_ID-$run" 2>&1 | grep -E "peak|Error|error|OutOfMemory|train_runtime|'loss'" || true
done
