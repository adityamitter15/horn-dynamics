#!/usr/bin/env bash
# Experiment E6: how large must a HORN be before a second GPU helps?
#
#   bash kaggle/e6_scaling.sh OUTPUT_DIR
#
# In E2 the networks were so small that launching operations took most of the time, and two
# GPUs were no faster than one. Here the global batch stays at 1024 and the network grows.
# It stops at 512 nodes: with 1024, the five arrays kept for the backward pass (784 steps x
# 1024 sequences x 1024 nodes) need 15.3 GiB, and one T4 has 14.6.
# Also times the hand-derived backward pass against automatic differentiation on one GPU.
# Run it on its own: another job on the GPUs would spoil the timings.
#
# Dry run on a laptop:
#   ALLOW_CPU=1 STEPS=1 BATCH=8 NODES="4 8" EXTRA=--synthetic \
#       BENCH_ARGS="--time-steps 20 --repeats 2 --batch-size 4" bash kaggle/e6_scaling.sh /tmp/e6
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:?usage: bash kaggle/e6_scaling.sh OUTPUT_DIR}
PYTHON=${PYTHON:-python}
STEPS=${STEPS:-20}            # training steps per epoch
BATCH=${BATCH:-1024}          # global batch, the same on one and two GPUs
read -r -a nodes <<< "${NODES:-43 128 256 512}"
read -r -a bench_args <<< "${BENCH_ARGS:-}"
read -r -a extra <<< "${EXTRA:-}"
mkdir -p "$OUT"

gpus=$("$PYTHON" -c "import torch; print(torch.cuda.device_count())")
if [ "$gpus" -lt 2 ] && [ "${ALLOW_CPU:-0}" != 1 ]; then
    echo "Found $gpus GPU(s) but E6 needs 2 (set ALLOW_CPU=1 for a dry run without them)."
    exit 1
fi

echo "== E6: backward pass by hand against automatic differentiation, one GPU"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/bench.py --no-compile --ensembles 8 32 \
    --out "$OUT/bench" ${bench_args[@]+"${bench_args[@]}"}

# Epoch 2 is the one to read, because epoch 1 includes warm-up.
echo "== E6: one GPU against two, growing network, global batch $BATCH"
for n in "${nodes[@]}"; do
    run=(scripts/train_smnist.py --model horn --nodes "$n" --ensemble 1 --batch-size "$BATCH"
         --limit-train $((BATCH * STEPS)) --epochs 2 --clip 1 --skip-test ${extra[@]+"${extra[@]}"})
    CUDA_VISIBLE_DEVICES=0 "$PYTHON" "${run[@]}" --out "$OUT/ddp/n${n}_1gpu" \
        | grep "^epoch 2" | sed "s/^/$n nodes, 1 GPU:  /"
    "$PYTHON" -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 \
        --master_port=29511 "${run[@]}" --out "$OUT/ddp/n${n}_2gpu" \
        | grep "^epoch 2" | sed "s/^/$n nodes, 2 GPUs: /"
done
