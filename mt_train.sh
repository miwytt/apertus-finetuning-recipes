#!/bin/bash
#SBATCH --job-name=mt-sft
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/mt-sft-%j.log

# Translation SFT of Apertus 1.5 8B on one mix (configs/sft_mt.yaml), logged to W&B (michelle-wastl/apertus-mt-sft).
# 8 nodes x 4 GPUs x one packed row of up to 16,384 tokens = ~0.5M tokens per optimizer step. Usage, from the repository root:
#   sbatch mt_train.sh edu-random [extra sft_train.py arguments]
# With fewer nodes, raise --gradient_accumulation_steps to keep 32 rows per step.
set -euo pipefail
MIX=${1:?mix: edu-random or next10-random}
shift
cd "${SLURM_SUBMIT_DIR:?}"
VENV=${VENV:-$SCRATCH/venvs/apertus15-train}
ACCELERATE_CONFIG=${ACCELERATE_CONFIG:-configs/zero3_multinode.yaml}
MIXES=/capstor/store/cscs/swissai/infra01/mt_sft_apertus_v2/data/train/mixes/v1
RUN=$MIX+europarl-$(git rev-parse --short HEAD)-$SLURM_JOB_ID
OUTPUT=$SCRATCH/mt-sft/runs/$RUN
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: commit before training"; exit 1; }
mkdir -p "$OUTPUT"
export WANDB_ENTITY=michelle-wastl WANDB_PROJECT=apertus-mt-sft WANDB_DIR=$OUTPUT
export MAIN=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
echo "run $RUN on $SLURM_JOB_NUM_NODES nodes, output $OUTPUT"
srun --kill-on-bad-exit=1 --environment=apertus15 bash -c "cd $PWD && \"$VENV/bin/accelerate\" launch --config_file $ACCELERATE_CONFIG \
    --num_machines $SLURM_JOB_NUM_NODES --num_processes $((4 * SLURM_JOB_NUM_NODES)) \
    --machine_rank \$SLURM_NODEID --main_process_ip $MAIN --main_process_port 29500 \
    sft_train.py --config configs/sft_mt.yaml \
    --train_files '$MIXES/$MIX+europarl/train/*.parquet' --run_name $RUN --output_dir $OUTPUT $*"
