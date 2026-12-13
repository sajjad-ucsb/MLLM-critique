#!/bin/bash
# Generate all conditions for the API-served MLLMs (OpenAI-compatible endpoints,
# see src/generation/generate_api.py). Network-bound, no GPU required.
#
#     qwen3 -> Qwen3.5-397B-A17B   (NRP; NRP_API_KEY, NRP_BASE_URL)
#     gemma -> Gemma-4-31B          (NRP)
#     kimi  -> Kimi-K2.6            (OpenRouter; OPENROUTER_API_KEY)
#     gpt-5.5                       (OpenAI; OPENAI_API_KEY)
#
# Eight conditions each: six prompt conditions plus two length-matched ones.
# In the paper Kimi-K2.6 and GPT-5.5 were run with CONDITIONS="focused matched60".
#
#     export NRP_API_KEY=...
#     bash scripts/run_generate_api_all.sh
#     MODELS="kimi gpt-5.5" CONDITIONS="focused matched60" bash scripts/run_generate_api_all.sh
#
# PARALLEL_CELLS cells run at once, each with CONCURRENCY in-flight requests,
# so total in-flight = PARALLEL_CELLS * CONCURRENCY. Keep that modest on shared
# endpoints. Every cell is resumable, so re-running is safe.
set -u
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"qwen3 gemma"}
CONDITIONS=${CONDITIONS:-"focused matched60 matched45 short natural 3in1 initial bare"}
PARALLEL_CELLS=${PARALLEL_CELLS:-4}
CONCURRENCY=${CONCURRENCY:-6}
LOGDIR=outputs/logs/api
mkdir -p "$LOGDIR"

# build the cell list; conditions are ordered so the paper-critical ones
# (primary condition, then the length-matched pair) complete first
JOBS=()
for m in $MODELS; do
  for c in $CONDITIONS; do
    JOBS+=("$m $c")
  done
done
echo "cells: ${#JOBS[@]}  parallel=$PARALLEL_CELLS  concurrency=$CONCURRENCY  ($((PARALLEL_CELLS * CONCURRENCY)) in flight)"

run_cell () {
  set -- $1
  local m=$1 c=$2
  local log="$LOGDIR/${m}_${c}.log"
  echo "[api] START $m/$c $(date +%H:%M:%S)"
  python src/generation/generate_api.py \
      --model "$m" --condition "$c" --concurrency "$CONCURRENCY" > "$log" 2>&1
  echo "[api] DONE  $m/$c rc=$? $(date +%H:%M:%S)"
}
export -f run_cell
export CONCURRENCY LOGDIR

printf '%s\n' "${JOBS[@]}" | xargs -I{} -P "$PARALLEL_CELLS" bash -c 'run_cell "$@"' _ {}

echo "API ALL DONE $(date +%H:%M:%S)"
