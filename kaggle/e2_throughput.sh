#!/usr/bin/env bash
# Experiments E1 and E2: parity with the reference, then speed on one and two GPUs.
#
#   bash kaggle/e2_throughput.sh OUTPUT_DIR
#
# Run it on its own: another job on the GPUs would spoil the timings.
# The reference code is cloned to REF (default /tmp/horn_ref), never into this repo.
#
# Dry run on a laptop:
#   ALLOW_CPU=1 STEPS=1 BENCH_ARGS="--time-steps 20 --repeats 2 --batch-size 4 --no-compile" \
#       bash kaggle/e2_throughput.sh /tmp/e2
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:?usage: bash kaggle/e2_throughput.sh OUTPUT_DIR}
PYTHON=${PYTHON:-python}
REF=${REF:-/tmp/horn_ref}
STEPS=${STEPS:-20}            # training steps per epoch in the one and two GPU runs
read -r -a bench_args <<< "${BENCH_ARGS:-}"
mkdir -p "$OUT"

gpus=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())")
if [ "$gpus" -lt 2 ] && [ "${ALLOW_CPU:-0}" != 1 ]; then
    echo "Found $gpus GPU(s) but E2 needs 2 (set ALLOW_CPU=1 for a dry run without them)."
    exit 1
fi
[ -f "$REF/model.py" ] || git clone --quiet --depth 1 https://github.com/exilef/horn "$REF"

echo "== E1: parity with the reference"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/check_reference.py --ref "$REF/model.py" --out "$OUT/parity.json"

echo "== E2: one GPU"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/bench.py --ref "$REF/model.py" --ensembles 8 32 \
    --out "$OUT/bench" ${bench_args[@]+"${bench_args[@]}"}

# The global batch is the same on one and two GPUs. Epoch 2 is the one to read,
# because epoch 1 includes warm-up.
echo "== E2: one GPU against two, whole training steps"
for setting in "3 64" "8 512"; do
    read -r k batch <<< "$setting"
    run=(scripts/train_smnist.py --model horn --size 2.5k --ensemble "$k" --batch-size "$batch"
         --limit-train $((batch * STEPS)) --epochs 2)
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" "${run[@]}" --out "$OUT/ddp/k${k}_batch${batch}_1gpu" \
        | grep "^epoch 2" | sed "s/^/K=$k batch $batch, 1 GPU:  /"
    "$PYTHON" -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 \
        --master_port=29511 "${run[@]}" --out "$OUT/ddp/k${k}_batch${batch}_2gpu" \
        | grep "^epoch 2" | sed "s/^/K=$k batch $batch, 2 GPUs: /"
done
