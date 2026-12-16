#!/bin/bash
# Learning-rate sweep before the full runs: 700 steps (~0.35B tokens, a fifth of an epoch) of the edu-random mix per
# rate, validation every 175 steps, the final model saved for a BOUQuET quick check. 4 nodes x gradient accumulation 2
# keep the 32 rows per step of the full runs and pass the shared queue more easily. Usage, from the repository root:
#   ./mt_lr_sweep.sh
set -euo pipefail
for lr in 1e-5 2e-5 5e-5; do
    env -u LD_LIBRARY_PATH sbatch --nodes=4 --time=04:00:00 --job-name="mt-sft-lr$lr" mt_train.sh edu-random --gradient_accumulation_steps 2 \
        --learning_rate "$lr" --max_steps 700 --eval_steps 175 --save_strategy no
done
