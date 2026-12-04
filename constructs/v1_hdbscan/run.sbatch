#!/usr/bin/env bash
#SBATCH --job-name=constructs
#SBATCH --partition=awang
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/vr359/cs6850/project_6850/constructs/logs/%x_%j.out
#SBATCH --error=/home/vr359/cs6850/project_6850/constructs/logs/%x_%j.out
# Construct extraction pipeline: start a vLLM server for Qwen3.5-9B, extract, cluster + label, print samples.
#   sbatch run.sbatch [LIMIT] [RUN_NAME]
#   LIMIT=0 means the full corpus.  e.g. test: sbatch run.sbatch 20 test20 ; full: sbatch run.sbatch 0 full
set -euo pipefail
LIMIT=${1:-20}; RUN=${2:-test$LIMIT}
HERE=/home/vr359/cs6850/project_6850/constructs/v1_hdbscan
DATA=/home/vr359/cs6850/project_6850/data/updated
OUT=$DATA/constructs/$RUN
CACHE=$DATA/constructs/cache
PY=/share/awang/vr359/envs/constructs/bin/python
VLLM=/home/vr359/miniconda3/envs/ab/bin/vllm
MODEL=Qwen/Qwen3.5-9B
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))

export HF_HUB_CACHE=/share/awang/models HF_XET_CACHE=/share/awang/models/xet HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=/share/awang/vr359/cache/vllm TRITON_CACHE_DIR=/share/awang/vr359/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/share/awang/vr359/cache/torchinductor
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PATH="$(dirname "$VLLM"):$PATH"   # vLLM JIT-compiles kernels with the env's ninja
mkdir -p "$OUT" "$CACHE" "$HERE/logs"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} gpus=${CUDA_VISIBLE_DEVICES:-} limit=$LIMIT run=$RUN port=$PORT start=$(date)"

# --generation-config vllm: ignore the checkpoint's default sampling params (penalties etc.) so temp 0 is plain greedy.
# Qwen3.5-9B weights live in a personal cache (the shared /share/awang/models copy has only config.json).
HF_HUB_CACHE=/share/awang/vr359/hf_cache "$VLLM" serve "$MODEL" --served-model-name "$MODEL" --port "$PORT" --host 127.0.0.1 \
  --max-model-len 8192 --language-model-only --generation-config vllm \
  --gpu-memory-utilization 0.80 --seed 0 > "$OUT/vllm_server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM server died"; tail -50 "$OUT/vllm_server.log"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM server not healthy after 30 min"; exit 1; }
echo "server up $(date)"

LIMIT_ARG=(); [[ "$LIMIT" != 0 ]] && LIMIT_ARG=(--limit "$LIMIT")
MCS=5; [[ "$LIMIT" != 0 && "$LIMIT" -le 100 ]] && MCS=2   # tiny test runs need tiny clusters
cd "$HERE"
"$PY" extract.py --input "$DATA/corpus.jsonl" --out-dir "$OUT" --cache-dir "$CACHE" \
  --base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" "${LIMIT_ARG[@]}"
"$PY" cluster.py --extract-dir "$OUT" --cache-dir "$CACHE" --base-url "http://127.0.0.1:$PORT/v1" \
  --model "$MODEL" --min-cluster-size "$MCS"
"$PY" show_samples.py "$OUT/extractions.jsonl" -n 3
echo "done $(date)"
