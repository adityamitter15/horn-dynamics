#!/usr/bin/env bash
# A fairer chance for the GRU and LSTM in E3: three learning rates with gradient clipping.
#
#   bash scripts/tune_gated.sh OUTPUT_DIR
#
# E3 uses the settings of the reference HORN code for every model (learning rate 0.01, no
# clipping). Here each model gets 3 learning rates x 3 seeds, clipped at norm 1, 10 epochs.
# Runs on the CPU, JOBS runs at a time with one thread each.
# Dry run: EPOCHS=1 EXTRA="--synthetic --limit-train 64" bash scripts/tune_gated.sh /tmp/tune
set -euo pipefail
cd "$(dirname "$0")/.."

export OUT=${1:?usage: bash scripts/tune_gated.sh OUTPUT_DIR}
export PYTHON=${PYTHON:-python} EPOCHS=${EPOCHS:-10} DATA=${DATA:-data} EXTRA=${EXTRA:-}
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT"
# Fetch MNIST once, before the runs start, so they never write the same files.
"$PYTHON" -c "import os; from horndyn.tasks import mnist_splits; mnist_splits(os.environ['DATA'])" > /dev/null

one_run() {
    local run="$OUT/$1_lr$2_seed$3"
    # shellcheck disable=SC2086  # EXTRA holds several arguments
    if "$PYTHON" scripts/train_smnist.py --model "$1" --size 2.5k --lr "$2" --seed "$3" --clip 1 \
        --epochs "$EPOCHS" --workers 0 --data "$DATA" --out "$run" $EXTRA > "$run.txt" 2>&1; then
        echo "$(basename "$run"): $(grep '^test accuracy' "$run.txt")"
    else
        echo "$(basename "$run") failed, see $run.txt"
        return 1
    fi
}
export -f one_run

for seed in 1 2 3; do
    for lr in 0.001 0.003 0.01; do
        for model in gru lstm; do
            echo "$model $lr $seed"
        done
    done
done | xargs -P "${JOBS:-4}" -L 1 bash -c 'one_run "$@"' one_run
