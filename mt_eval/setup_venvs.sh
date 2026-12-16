#!/bin/bash
# Scorer and COMET-Kiwi venvs for mt_eval/score.py, on top of the Apertus 1.5 container's Python 3.12 and torch.
# rl-infra's setup-scorer.sh / setup-kiwi.sh need uv and the nemo-rl container; this pins the same packages
# (requirements-scorer.txt without ctfalign, requirements-kiwi.txt) with pip. Run inside the container:
#   srun -p debug --environment=apertus15 bash mt_eval/setup_venvs.sh
set -euo pipefail
RL=${RL_INFRA:-/capstor/store/cscs/swissai/infra01/mt_sft_apertus_v2/experiments/rl-infra}/backends/nemo-rl/mt
OPT_SITE=$(/opt/venv/bin/python -c "import site; print(site.getsitepackages()[0])")
build() {  # venv, requirements, extra packages
    [ -x "$1/bin/python" ] || python -m venv "$1"
    # The container python is itself a venv (/opt/venv): expose its packages behind the venv's own.
    echo "$OPT_SITE" > "$1/lib/python3.12/site-packages/opt_venv.pth"
    /opt/venv/bin/pip freeze | grep -iE "^(torch|triton)==" > "$1/constraints.txt"
    "$1/bin/pip" install -q -c "$1/constraints.txt" -r <(grep -v '^ctfalign' "$2") "${@:3}"
}
SCORER=${SCORER_VENV:-$SCRATCH/venvs/mt-scorer}
KIWI=${KIWI_VENV:-$SCRATCH/venvs/mt-kiwi}
build "$SCORER" "$RL/requirements-scorer.txt" pyarrow  # score.py reads and writes Parquet
"$SCORER/bin/python" -c "import torch, transformers, fasttext, pyarrow, sacrebleu, sentencepiece; print('scorer', torch.__version__, transformers.__version__)"
build "$KIWI" "$RL/requirements-kiwi.txt"
"$KIWI/bin/python" -c "import torch, numpy, comet; assert torch.version.cuda; print('kiwi', torch.__version__, numpy.__version__)"
