#!/bin/bash
# Image-grounding control arms for the API-served models.
#
# Three arms per (model, condition):
#   correct  — the post's own image           (already produced by the main run)
#   shuffled — a deranged/wrong image, correct text
#   none     — text only, no image at all
#
# The text-only arm separates residual correct-vs-shuffled similarity caused by
# the shared post text from a model-specific critiquing style.
# Qwen3.5 and Gemma-4 were run on all 1,227 posts; Kimi-K2.6 and GPT-5.5 with
#     MODELS="kimi gpt-5.5" CONDITIONS=focused IDS=data/splits/test_ids_op_clean_g500.txt
#
#     export NRP_API_KEY=...
#     bash scripts/run_grounding_api.sh
set -u
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"qwen3 gemma"}
CONDITIONS=${CONDITIONS:-"focused short initial"}
ARMS=${ARMS:-"shuffled none"}
IDS=${IDS:-data/splits/test_ids_op_clean.txt}
PARALLEL=${PARALLEL:-4}
CONCURRENCY=${CONCURRENCY:-5}
LOGDIR=outputs/logs/grounding
mkdir -p "$LOGDIR"

JOBS=()
for m in $MODELS; do for c in $CONDITIONS; do for a in $ARMS; do
  JOBS+=("$m $c $a")
done; done; done
echo "grounding cells: ${#JOBS[@]}  parallel=$PARALLEL concurrency=$CONCURRENCY"

run_cell () {
  set -- $1
  local m=$1 c=$2 a=$3
  echo "[grd] START $m/$c/$a $(date +%H:%M:%S)"
  python src/generation/generate_api.py \
      --model "$m" --condition "$c" --image-mode "$a" --test_ids "$IDS" \
      --concurrency "$CONCURRENCY" > "$LOGDIR/${m}_${c}_${a}.log" 2>&1
  echo "[grd] DONE  $m/$c/$a rc=$? $(date +%H:%M:%S)"
}
export -f run_cell
export CONCURRENCY LOGDIR IDS

printf '%s\n' "${JOBS[@]}" | xargs -I{} -P "$PARALLEL" bash -c 'run_cell "$@"' _ {}
echo "GROUNDING ALL DONE $(date +%H:%M:%S)"
