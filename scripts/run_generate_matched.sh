#!/bin/bash
# Generate the two length-matched conditions for the five locally run models.
#
#   matched60 : "Provide a focused critique in 30-60 words"  (targets human mean 54)
#   matched45 : "Provide a focused critique in 20-45 words"  (targets human median 36)
#
# Both are CAPPED-PLAIN with only the word range changed, so length is the sole
# manipulated variable relative to the paper's primary condition.
#
# Sharding works like scripts/run_evaluate.sh: one job per GPU, and
# several nodes can cooperate via GROUP / NGROUPS.
#
#     GROUP=0 NGROUPS=2 bash scripts/run_generate_matched.sh   # node A
#     GROUP=1 NGROUPS=2 bash scripts/run_generate_matched.sh   # node B
#
# Generation is resumable: src/generation/generate_local.py skips post_ids already in the output
# file, so re-running after an interruption picks up where it stopped.
set -u
cd "$(dirname "$0")/.."

PARQUET=data/processed/rpcd_filtered_op_clean.parquet
IDS=data/splits/test_ids_op_clean.txt
LOGDIR=outputs/logs/matched
NGPU=${NGPU:-4}
GROUP=${GROUP:-0}
NGROUPS=${NGROUPS:-1}
SLOTS=$((NGPU * NGROUPS))

# Llama-3.2-11B-Vision needs ~2 GPUs on 32 GB cards; with smaller cards run it
# separately with CUDA_VISIBLE_DEVICES set to two devices.

mkdir -p "$LOGDIR" outputs/responses

MODELS=(
  "Qwen/Qwen2-VL-7B-Instruct"
  "llava-hf/llava-v1.6-mistral-7b-hf"
  "llava-hf/llava-onevision-qwen2-7b-ov-hf"
  "meta-llama/Llama-3.2-11B-Vision-Instruct"
  "OpenGVLab/InternVL3-8B"
)
CONDITIONS=(matched60 matched45)

JOBS=()
for m in "${MODELS[@]}"; do
  for c in "${CONDITIONS[@]}"; do
    JOBS+=("$m $c")
  done
done

echo "total jobs: ${#JOBS[@]}  group $GROUP/$NGROUPS, $NGPU GPUs ($SLOTS global slots)"

run_shard () {
  local shard=$1
  local slot=$((GROUP * NGPU + shard))
  local i=0
  for job in "${JOBS[@]}"; do
    if [ $((i % SLOTS)) -eq "$slot" ]; then
      set -- $job
      local model=$1 cond=$2
      local stem="${model##*/}"
      local out="outputs/responses/${stem}_${cond}.jsonl"
      local log="$LOGDIR/${stem}_${cond}.log"

      # resume / skip: complete when every clean post is present
      local want have
      want=$(wc -l < "$IDS")
      have=0
      [ -f "$out" ] && have=$(wc -l < "$out")
      if [ "$have" -ge "$want" ]; then
        echo "[gpu$shard] skip (done) ${stem}_${cond} ($have/$want)"
        i=$((i + 1)); continue
      fi

      echo "[gpu$shard] START ${stem}_${cond} at $have/$want $(date +%H:%M:%S)"
      CUDA_VISIBLE_DEVICES=$shard \
        python src/generation/generate_local.py \
          --model     "$model" \
          --parquet   "$PARQUET" \
          --test_ids  "$IDS" \
          --$cond > "$log" 2>&1
      echo "[gpu$shard] DONE  ${stem}_${cond} rc=$? $(date +%H:%M:%S)"
    fi
    i=$((i + 1))
  done
}

for s in $(seq 0 $((NGPU - 1))); do
  run_shard "$s" &
done
wait
echo "ALL DONE $(date +%H:%M:%S)"
