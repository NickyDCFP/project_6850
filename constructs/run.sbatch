#!/usr/bin/env bash
#SBATCH --job-name=lexis
#SBATCH --partition=awang
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/vr359/cs6850/project_6850/constructs/logs/%x_%j.out
#SBATCH --error=/home/vr359/cs6850/project_6850/constructs/logs/%x_%j.out
# AI-Construct-Lexis-style pipeline on abstracts with Qwen3.5-9B (vLLM):
#   extract (entities, then relationships) -> harmonize (LLM grouping + merge) -> characterize -> samples
#   sbatch run.sbatch [LIMIT] [RUN_NAME] [MIN_PAPERS]     LIMIT=0 means the full corpus
#   test: sbatch run.sbatch 20 lexis_test20 1      full: sbatch run.sbatch 0 lexis_full 3
set -euo pipefail
LIMIT=${1:-20}; RUN=${2:-lexis_test$LIMIT}; MIN_PAPERS=${3:-3}
HERE=/home/vr359/cs6850/project_6850/constructs
DATA=/home/vr359/cs6850/project_6850/data/updated
OUT=$DATA/constructs/$RUN
CACHE=$DATA/constructs/cache_lexis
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

# Qwen3.5-9B weights live in a personal cache (the shared /share/awang/models copy has only config.json).
# --generation-config vllm: ignore the checkpoint's default sampling params so temperature 0 is plain greedy.
HF_HUB_CACHE=/share/awang/vr359/hf_cache "$VLLM" serve "$MODEL" --served-model-name "$MODEL" \
  --port "$PORT" --host 127.0.0.1 --max-model-len 8192 --language-model-only --generation-config vllm \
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

URL="http://127.0.0.1:$PORT/v1"
LIMIT_ARG=(); [[ "$LIMIT" != 0 ]] && LIMIT_ARG=(--limit "$LIMIT")
cd "$HERE"
"$PY" extract.py --input "$DATA/corpus.jsonl" --out-dir "$OUT" --cache-dir "$CACHE" --base-url "$URL" \
  --model "$MODEL" "${LIMIT_ARG[@]}"
"$PY" harmonize.py --extract-dir "$OUT" --cache-dir "$CACHE" --base-url "$URL" --model "$MODEL"
"$PY" characterize.py --harmonized-dir "$OUT/harmonized" --cache-dir "$CACHE" --base-url "$URL" \
  --model "$MODEL" --min-papers "$MIN_PAPERS"
"$PY" show_samples.py "$OUT/extractions.jsonl" -n 3
echo "done $(date)"
