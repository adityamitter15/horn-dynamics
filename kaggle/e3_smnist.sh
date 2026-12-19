#!/usr/bin/env bash
# Experiment E3: sequential MNIST at about 2.5k parameters, 3 seeds per model.
#
#   bash kaggle/e3_smnist.sh OUTPUT_DIR [extra train_smnist.py arguments]
#
# Uses two GPUs as two separate workers, one job on each:
#   GPU 0: HORN-43, three seeds trained together as one ensemble
#   GPU 1: GRU-25 and LSTM-22, seeds 1, 2 and 3, one after another
# These networks are too small to gain much from splitting one batch over two GPUs.
#
# EPOCHS (default 10) can be set in the environment. Extra arguments go to every run.
# Dry run on a laptop: ALLOW_CPU=1 EPOCHS=1 bash kaggle/e3_smnist.sh /tmp/e3 --synthetic --limit-train 64
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:?usage: bash kaggle/e3_smnist.sh OUTPUT_DIR [extra arguments]}
shift
EPOCHS=${EPOCHS:-10}
PYTHON=${PYTHON:-python}
mkdir -p "$OUT"

# Without this check a missing second GPU would mean training on the CPU without saying so.
gpus=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())")
if [ "$gpus" -lt 2 ] && [ "${ALLOW_CPU:-0}" != 1 ]; then
    echo "Found $gpus GPU(s) but E3 needs 2 (set ALLOW_CPU=1 for a dry run without them)."
    exit 1
fi

# Fetch MNIST once, before the two jobs start, so they never write the same files.
"$PYTHON" -c "from horndyn.tasks import mnist_splits; mnist_splits('data')" > /dev/null

run_horn() {
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/train_smnist.py --model horn --size 2.5k \
        --ensemble 3 --seed 1 --epochs "$EPOCHS" --out "$OUT/horn43_k3_seed1" "$@"
}

run_gated() {
    local seed model
    for seed in 1 2 3; do
        for model in gru lstm; do
            CUDA_VISIBLE_DEVICES=1 "$PYTHON" scripts/train_smnist.py --model "$model" --size 2.5k \
                --seed "$seed" --epochs "$EPOCHS" --out "$OUT/${model}_seed${seed}" "$@"
        done
    done
}

run_horn "$@" > "$OUT/horn.txt" 2>&1 &
horn_pid=$!
run_gated "$@" > "$OUT/gated.txt" 2>&1 &
gated_pid=$!

# Show both logs while they run, and stop showing them when the script ends.
tail -n +1 -f "$OUT/horn.txt" "$OUT/gated.txt" &
tail_pid=$!
trap 'kill "$tail_pid" 2> /dev/null || true' EXIT

status=0
wait "$horn_pid" || { echo "HORN job failed, see $OUT/horn.txt"; status=1; }
wait "$gated_pid" || { echo "GRU/LSTM job failed, see $OUT/gated.txt"; status=1; }
sleep 1  # let tail print the last lines

echo
echo "Test accuracy at the best validation epoch:"
grep -H "^test accuracy" "$OUT/horn.txt" "$OUT/gated.txt" || true
exit "$status"
