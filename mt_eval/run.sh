#!/bin/bash
#SBATCH --job-name=mt-eval --account=infra01 --partition=normal --nodes=1 --ntasks-per-node=1 --time=04:00:00 --output=logs/mt-eval-%j.log
# Translate the BOUQuET dev panel with a model, then score it: sbatch mt_eval/run.sh <model dir> <name> [--quick]
set -euo pipefail
MODEL=${1:?model directory}; NAME=${2:?output name}; shift 2
cd "${SLURM_SUBMIT_DIR:?}"
ROOT=/capstor/store/cscs/swissai/infra01/mt_sft_apertus_v2
PANEL=${PANEL:-$ROOT/data/dev/v3/bouquet_dev.parquet}
OUT=$SCRATCH/mt-eval/$NAME/translations.parquet
GLOTLID=$(ls $SCRATCH/hf/hub/models--cis-lmu--glotlid/snapshots/*/model.bin)
BASE=$(sed -n 's/^model_name_or_path: *//p' configs/sft_mt.yaml)
# A trained model directory needs the base model's file layout for vLLM.
[ ! -e $MODEL/model.safetensors ] || python3 mt_eval/vllm_layout.py $MODEL $BASE
srun --environment=apertus15 bash -c "cd $PWD && set -e
    [ -e $OUT ] || $SCRATCH/venvs/apertus15-train/bin/python mt_eval/generate.py --model $MODEL --panel $PANEL --output $OUT $*
    $SCRATCH/venvs/mt-scorer/bin/python mt_eval/score.py $OUT --rl-infra $ROOT/experiments/rl-infra \
        --walar $ROOT/experiments/WALAR --glotlid $GLOTLID --cometkiwi-python $SCRATCH/venvs/mt-kiwi/bin/python"
