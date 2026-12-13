#!/bin/bash
# Shuffled-image and text-only generation for the locally run MLLMs. Together
# with the correct-image runs these give the three-arm grounding analysis
# (correct / shuffled / text-only).
#
# Uses a fixed 500-post subset (data/splits/test_ids_op_clean_g500.txt); the
# full 1,227 posts take roughly 140 GPU-hours across all cells.
#
# One cell per GPU. Llama-3.2-11B is excluded here — at 11B with tiled
# cross-attention it needs two GPUs, so run it separately:
#     CUDA_VISIBLE_DEVICES=2,3 MODELS="meta-llama/Llama-3.2-11B-Vision-Instruct" \
#         NGPU=1 bash scripts/run_grounding_local.sh
#
#     NGPU=2 CONDITIONS=short bash scripts/run_grounding_local.sh
set -u
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD"

IDS=${IDS:-data/splits/test_ids_op_clean_g500.txt}
PARQUET=data/processed/rpcd_filtered_op_clean.parquet
LOGDIR=outputs/logs/grounding
# GPUS lists the physical GPU ids to use, so a node with some GPUs already
# busy can still run cells on the free ones (e.g. GPUS="2 3").
GPUS=${GPUS:-"0 1 2 3"}
read -r -a GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}
# `short` first: it is capped and therefore several times faster than `initial`
CONDITIONS=${CONDITIONS:-"focused short initial"}
ARMS=${ARMS:-"none shuffled"}
MODELS=${MODELS:-"Qwen/Qwen2-VL-7B-Instruct llava-hf/llava-v1.6-mistral-7b-hf llava-hf/llava-onevision-qwen2-7b-ov-hf OpenGVLab/InternVL3-8B"}
mkdir -p "$LOGDIR"

JOBS=()
for c in $CONDITIONS; do for a in $ARMS; do for m in $MODELS; do
  JOBS+=("$m $c $a")
done; done; done
echo "local grounding cells: ${#JOBS[@]}  gpus=[$GPUS]  ids=$IDS"

run_shard () {
  local shard=$1 i=0
  for job in "${JOBS[@]}"; do
    if [ $((i % NGPU)) -eq "$shard" ]; then
      set -- $job
      local model=$1 cond=$2 arm=$3
      local stem="${model##*/}"
      local suffix; [ "$arm" = "none" ] && suffix=textonly || suffix=shuffled
      local out="outputs/responses/${stem}_${suffix}_${cond}.jsonl"
      local want; want=$(grep -c . "$IDS")
      local have=0; [ -f "$out" ] && have=$(wc -l < "$out")
      if [ "$have" -ge "$want" ]; then
        echo "[gpu${GPU_ARR[$shard]}] skip (done) ${stem}_${suffix}_${cond} ($have/$want)"
        i=$((i + 1)); continue
      fi
      echo "[gpu${GPU_ARR[$shard]}] START ${stem}_${suffix}_${cond} at $have/$want $(date +%H:%M:%S)"
      CUDA_VISIBLE_DEVICES=${GPU_ARR[$shard]} \
        python src/grounding/generate_controls_local.py --model "$model" --condition "$cond" \
          --image-mode "$arm" --parquet "$PARQUET" --test_ids "$IDS" \
          > "$LOGDIR/${stem}_${suffix}_${cond}.log" 2>&1
      echo "[gpu${GPU_ARR[$shard]}] DONE  ${stem}_${suffix}_${cond} rc=$? $(date +%H:%M:%S)"
    fi
    i=$((i + 1))
  done
}

for s in $(seq 0 $((NGPU - 1))); do run_shard "$s" & done
wait
echo "LOCAL GROUNDING ALL DONE $(date +%H:%M:%S)"
