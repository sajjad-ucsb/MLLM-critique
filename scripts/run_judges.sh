#!/usr/bin/env bash
# Run the four LLM judges (GPT-4o, GPT-5.5, Gemini-3.1-Pro, Claude) over a
# blinded annotation sheet built by src/annotation/build_sheets.py.
#
#   TASK=similarity  1-5 substantive-similarity rating (same task as the humans)
#   TASK=usefulness  pairwise "which critique is more useful to the photographer"
#
# API keys are read from the environment: OPENAI_API_KEY, OPENROUTER_API_KEY,
# ANTHROPIC_API_KEY. Judges whose key is missing are skipped.
#
#     TASK=usefulness DIR=outputs/annotation_clean bash scripts/run_judges.sh
#     TASK=similarity DIR=outputs/annotation_v2    bash scripts/run_judges.sh
#
# Order-swap check: python src/annotation/swap_sheet.py DIR/sheet.csv, then run the
# judge again with SHEET=DIR/sheet_swapped.csv SUFFIX=_swapped.
set -euo pipefail
cd "$(dirname "$0")/.."

TASK=${TASK:-similarity}
DIR=${DIR:-outputs/annotation_clean}
SHEET=${SHEET:-$DIR/sheet.csv}
SUFFIX=${SUFFIX:-}
JUDGES=${JUDGES:-"gpt4o gpt55 gemini claude"}
mkdir -p outputs/logs

case "$TASK" in
  similarity) SCRIPT=src/judges/judge_similarity.py ;;
  usefulness) SCRIPT=src/judges/judge_usefulness.py ;;
  *) echo "TASK must be similarity or usefulness"; exit 1 ;;
esac
N_ROWS=$(($(wc -l < "$SHEET") - 1))

run() {  # name provider model key_env extra-args...
  local name=$1 provider=$2 model=$3 key_env=$4; shift 4
  if [[ -z "${!key_env:-}" ]]; then
    echo "== ${name}: ${key_env} not set, skipping"; return
  fi
  local out="${DIR}/judge_${TASK}_${name}${SUFFIX}.jsonl"
  if [[ -s "$out" ]] && [[ $(wc -l < "$out") -ge $N_ROWS ]]; then
    echo "== ${name}: already complete, skipping"; return
  fi
  echo "== ${name} (${provider}/${model})"
  python "$SCRIPT" \
      --sheet "$SHEET" --images-dir "$DIR/images" --output "$out" \
      --provider "$provider" --gpt-model "$model" \
      --concurrency 4 --delay 0 "$@" \
      > "outputs/logs/judge_${TASK}_${name}${SUFFIX}.log" 2>&1
  echo "   -> $(wc -l < "$out") rows"
}

for j in $JUDGES; do
  case "$j" in
    gpt4o)  run gpt4o  openai     gpt-4o                        OPENAI_API_KEY ;;
    gpt55)  run gpt55  openai     gpt-5.5                       OPENAI_API_KEY     --max-tokens 3000 ;;
    gemini) run gemini openrouter google/gemini-3.1-pro-preview OPENROUTER_API_KEY --max-tokens 4000 ;;
    claude) run claude anthropic  claude-opus-5                 ANTHROPIC_API_KEY  --max-tokens 3000 ;;
    *) echo "unknown judge $j" ;;
  esac
done
echo "done"
