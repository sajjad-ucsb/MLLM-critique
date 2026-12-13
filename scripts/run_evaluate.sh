#!/bin/bash
# Score every (model, condition) response file against the human references with
# all four metrics (ROUGE-L, SBERT cosine, BERTScore, BLEURT-20), plus the
# leave-one-out human agreement baseline, on the 1,227-post benchmark.
# Jobs are sharded across the GPUs on the node; missing response files are skipped.
#
# Llama's Multi-Hinted (3in1) and Multi-Plain (natural) cells use the -reppen
# generations, matching STEM_OVERRIDES in src/paper_tables/appendix_tables.py.
#
# Can span several GPU nodes. Each node runs with a distinct GROUP index and the
# same NGROUPS; jobs are dealt round-robin over NGPU*NGROUPS global slots, so the
# nodes cover disjoint subsets. Single node is the default (GROUP=0 NGROUPS=1).
#
#     # one node
#     bash scripts/run_evaluate.sh
#     # two nodes
#     GROUP=0 NGROUPS=2 bash scripts/run_evaluate.sh   # on node A
#     GROUP=1 NGROUPS=2 bash scripts/run_evaluate.sh   # on node B
#
# Re-running is safe: cells that already have all four metrics are skipped.
set -u
cd "$(dirname "$0")/.."

PARQUET=data/processed/rpcd_filtered_op_clean.parquet
IDS=data/splits/test_ids_op_clean.txt
OUTDIR=outputs/results_op_clean
LOGDIR=outputs/logs/evaluate
METRICS="rouge_l bertscore bertscore_real bleurt"
NGPU=${NGPU:-4}
GROUP=${GROUP:-0}
NGROUPS=${NGROUPS:-1}
SLOTS=$((NGPU * NGROUPS))

# BLEURT's TensorFlow backend claims the whole GPU on first use, starving the
# PyTorch models (roberta-large for BERTScore, mpnet for SBERT) that share it.
export TF_FORCE_GPU_ALLOW_GROWTH=true

mkdir -p "$OUTDIR" "$LOGDIR"

# MODELS_LIST / CONDITIONS_LIST override the defaults:
#     MODELS_LIST="Qwen3.5-397B-A17B Gemma-4-31B" bash scripts/run_evaluate.sh
if [ -n "${MODELS_LIST:-}" ]; then
  read -r -a MODELS <<< "$MODELS_LIST"
else
  MODELS=(
    "Qwen2-VL-7B-Instruct"
    "llava-v1.6-mistral-7b-hf"
    "llava-onevision-qwen2-7b-ov-hf"
    "Llama-3.2-11B-Vision-Instruct"
    "InternVL3-8B"
    # API-served models (see src/generation/generate_api.py); Kimi-K2.6 and GPT-5.5 were
    # run only in the primary condition (focused) and matched60
    "Qwen3.5-397B-A17B"
    "Gemma-4-31B"
    "Kimi-K2.6"
    "GPT-5.5"
  )
fi

# six prompt conditions plus the two length-matched variants of Capped-Plain
if [ -n "${CONDITIONS_LIST:-}" ]; then
  read -r -a CONDITIONS <<< "$CONDITIONS_LIST"
else
  CONDITIONS=(initial short focused natural 3in1 bare matched60 matched45)
fi

# build the job list: "<response_stem> <condition> <output_stem>"
JOBS=()
for m in "${MODELS[@]}"; do
  for c in "${CONDITIONS[@]}"; do
    stem="$m"
    if [ "$m" = "Llama-3.2-11B-Vision-Instruct" ] && { [ "$c" = "3in1" ] || [ "$c" = "natural" ]; }; then
      stem="Llama-3.2-11B-Vision-Instruct-reppen"
    fi
    JOBS+=("$stem $c")
  done
done

echo "total jobs: ${#JOBS[@]}  group $GROUP/$NGROUPS, $NGPU GPUs ($SLOTS global slots)"

run_shard () {
  local shard=$1                       # local GPU index on this node
  local slot=$((GROUP * NGPU + shard)) # global slot this worker owns
  local i=0
  for job in "${JOBS[@]}"; do
    if [ $((i % SLOTS)) -eq "$slot" ]; then
      set -- $job
      local stem=$1 cond=$2
      local jsonl="outputs/responses/${stem}_${cond}.jsonl"
      local out="$OUTDIR/${stem}_${cond}.json"
      local log="$LOGDIR/${stem}_${cond}.log"

      if [ ! -f "$jsonl" ]; then
        echo "[gpu$shard] MISSING $jsonl" | tee -a "$log"
        i=$((i + 1)); continue
      fi
      # Never evaluate a cell whose generation is still in progress: the result
      # would silently be computed over a partial subset of posts.
      n_have=$(wc -l < "$jsonl")
      n_want=$(grep -c . "$IDS")
      if [ "$n_have" -lt "$n_want" ]; then
        echo "[gpu$shard] WAIT ${stem}_${cond}: generation $n_have/$n_want — skipping"
        i=$((i + 1)); continue
      fi
      # resume: skip cells that already have all four metrics
      if [ -f "$out" ] && python3 -c "
import json,sys
d=json.load(open('$out')).get('metrics',{})
sys.exit(0 if all(k in d for k in '$METRICS'.split()) else 1)
" 2>/dev/null; then
        echo "[gpu$shard] skip (done) ${stem}_${cond}"
        i=$((i + 1)); continue
      fi

      echo "[gpu$shard] START ${stem}_${cond} $(date +%H:%M:%S)"
      CUDA_VISIBLE_DEVICES=$shard \
        python src/evaluation/score.py \
          --responses "$jsonl" \
          --output    "$out" \
          --parquet   "$PARQUET" \
          --metrics   $METRICS > "$log" 2>&1
      echo "[gpu$shard] DONE  ${stem}_${cond} rc=$? $(date +%H:%M:%S)"
    fi
    i=$((i + 1))
  done
}

for s in $(seq 0 $((NGPU - 1))); do
  run_shard "$s" &
done

# Human ceiling runs alongside on the last GPU of the last group only, so that
# multi-node runs do not compute it twice.
(
  if [ "$GROUP" -ne $((NGROUPS - 1)) ]; then
    exit 0
  fi
  out="$OUTDIR/human_baseline.json"
  if [ -f "$out" ] && python3 -c "
import json,sys
d=json.load(open('$out')).get('metrics',{})
sys.exit(0 if all(k in d for k in '$METRICS'.split()) else 1)
" 2>/dev/null; then
    echo "[human baseline] skip (done)"
  else
    echo "[human baseline] START $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=$((NGPU - 1)) \
      python src/evaluation/human_baseline.py \
        --parquet  "$PARQUET" \
        --test_ids "$IDS" \
        --output   "$out" \
        --metrics  $METRICS > "$LOGDIR/human_baseline.log" 2>&1
    echo "[human baseline] DONE rc=$? $(date +%H:%M:%S)"
  fi
) &

wait
echo "ALL DONE $(date +%H:%M:%S)"
