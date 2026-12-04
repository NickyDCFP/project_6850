#!/usr/bin/env bash
#SBATCH --job-name=lexis-curate
#SBATCH --partition=awang
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=/home/vr359/cs6850/project_6850/constructs/logs/%x_%j.out
#SBATCH --error=/home/vr359/cs6850/project_6850/constructs/logs/%x_%j.out
# Apply a manual curation file to a finished run, then re-characterize (unchanged groups hit the cache).
#   sbatch curate.sbatch RUN_NAME CURATION_CSV [MIN_PAPERS]
#   e.g. sbatch curate.sbatch lexis_full_v2 curation/curation_v2.csv 3     -> $DATA/constructs/lexis_full_v2/curated/
set -euo pipefail
RUN=$1; CURATION=$2; MIN_PAPERS=${3:-3}
HERE=/home/vr359/cs6850/project_6850/constructs
DATA=/home/vr359/cs6850/project_6850/data/updated
RUNDIR=$DATA/constructs/$RUN; OUT=$RUNDIR/curated
CACHE=$DATA/constructs/cache_lexis
PY=/share/awang/vr359/envs/constructs/bin/python
VLLM=/home/vr359/miniconda3/envs/ab/bin/vllm
MODEL=Qwen/Qwen3.5-9B
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
export VLLM_CACHE_ROOT=/share/awang/vr359/cache/vllm TRITON_CACHE_DIR=/share/awang/vr359/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/share/awang/vr359/cache/torchinductor HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PATH="$(dirname "$VLLM"):$PATH"
cd "$HERE"
"$PY" curate.py --extract-dir "$RUNDIR" --harmonized-dir "$RUNDIR/harmonized" --curation "$CURATION" --out-dir "$OUT"
cp "$CURATION" "$OUT/"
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
"$PY" characterize.py --harmonized-dir "$OUT" --cache-dir "$CACHE" --base-url "http://127.0.0.1:$PORT/v1" \
  --model "$MODEL" --min-papers "$MIN_PAPERS"
echo "done $(date)"
