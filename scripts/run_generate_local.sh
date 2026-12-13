#!/bin/bash
# Generate critiques with a locally hosted (Hugging Face) MLLM for one prompt
# condition. Three critiques per post; resumable (finished posts are skipped).
#
#     bash scripts/run_generate_local.sh <hf_model_id> <condition> [tag]
#
# conditions (paper name in brackets):
#     initial   [Open-Hinted]     short     [Capped-Hinted]
#     focused   [Capped-Plain]    bare      [Unguided]
#     natural   [Multi-Plain]     3in1      [Multi-Hinted]
#     matched60 [Capped-Plain, 30-60 words]   matched45 [Capped-Plain, 20-45 words]
#
# Models used in the paper:
#     Qwen/Qwen2-VL-7B-Instruct
#     llava-hf/llava-v1.6-mistral-7b-hf
#     llava-hf/llava-onevision-qwen2-7b-ov-hf
#     meta-llama/Llama-3.2-11B-Vision-Instruct
#     OpenGVLab/InternVL3-8B
#
# `tag` overrides the model part of the output filename. The paper's Llama
# Multi-Plain / Multi-Hinted cells were generated with repetition penalty under
# the tag Llama-3.2-11B-Vision-Instruct-reppen.
#
# Output: outputs/responses/<model>_<condition>.jsonl
set -e
cd "$(dirname "$0")/.."

MODEL="${1:?usage: run_generate_local.sh <hf_model_id> <condition> [tag]}"
COND="${2:?usage: run_generate_local.sh <hf_model_id> <condition> [tag]}"
TAG="${3:-}"

case "$COND" in
    initial)   FLAG="" ;;
    3in1)      FLAG="--three_in_one" ;;
    short|focused|natural|bare|matched60|matched45) FLAG="--$COND" ;;
    *) echo "unknown condition: $COND"; exit 1 ;;
esac
TAG_FLAG=""; [ -n "$TAG" ] && TAG_FLAG="--tag $TAG"

mkdir -p outputs/logs
LOG="outputs/logs/generate_${TAG:-${MODEL##*/}}_${COND}.log"
echo "Generating $MODEL ($COND) -> log: $LOG"
python src/generation/generate_local.py --model "$MODEL" $FLAG $TAG_FLAG 2>&1 | tee "$LOG"
