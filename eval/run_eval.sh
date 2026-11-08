#!/bin/bash
# Evaluate one checkpoint on every QA test set, one task per GPU, then print the
# accuracy table. Each task name maps to ${DATA_DIR}/<task>.jsonl.
set -e

# Resolve this script's own directory, so it works regardless of where the
# repository was cloned.
EVAL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${EVAL_DIR}"
echo pwd: $(pwd)

# REQUIRED: absolute path to the HuggingFace-format checkpoint to evaluate.
MODEL_PATH="${MODEL_PATH:-}"
# REQUIRED: directory holding one <task>.jsonl test file per task in TASKS.
DATA_DIR="${DATA_DIR:-}"
# REQUIRED: where predictions, per-task summaries and logs are written.
OUTPUT_DIR="${OUTPUT_DIR:-}"

if [ -z "${MODEL_PATH}" ] || [ -z "${DATA_DIR}" ] || [ -z "${OUTPUT_DIR}" ]; then
    echo "ERROR: set MODEL_PATH, DATA_DIR and OUTPUT_DIR before launching, either by" >&2
    echo "       editing this script or by exporting them, e.g.:" >&2
    echo "         MODEL_PATH=/path/to/merged_checkpoint \\" >&2
    echo "         DATA_DIR=/path/to/test_sets \\" >&2
    echo "         OUTPUT_DIR=/path/to/runs/eval bash $0" >&2
    exit 1
fi

TASKS=${TASKS:-"NQ hotpotqa 2wikiMQA TriviaQA PopQA SQuAD searchqa web_question MuSiQue BeerQA Bamboogle"}
# Comma-separated GPU ids. Tasks are dispatched round-robin over them, so three
# GPUs evaluate three test sets at a time.
GPUS=${GPUS:-0}
# Optional: tokenizer / chat template source, when the checkpoint ships none.
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
MAX_TOKENS=${MAX_TOKENS:-32}
BATCH_SIZE=${BATCH_SIZE:-200}

mkdir -p "${OUTPUT_DIR}/logs"

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_GPUS=${#GPU_LIST[@]}

EXTRA_ARGS=()
if [ -n "${TOKENIZER_PATH}" ]; then
    EXTRA_ARGS+=(--tokenizer_path "${TOKENIZER_PATH}")
fi

WAVE_PIDS=()
WAVE_TASKS=()
FAILED=()

# Wait for the tasks launched since the last call, recording any that failed so
# one bad test set does not silently vanish from the final table.
wait_wave() {
    local i
    for i in "${!WAVE_PIDS[@]}"; do
        if ! wait "${WAVE_PIDS[$i]}"; then
            FAILED+=("${WAVE_TASKS[$i]}")
        fi
    done
    WAVE_PIDS=()
    WAVE_TASKS=()
}

index=0
for task in ${TASKS}; do
    input_file="${DATA_DIR}/${task}.jsonl"
    if [ ! -f "${input_file}" ]; then
        echo "WARNING: ${input_file} not found, skipping ${task}" >&2
        continue
    fi

    gpu=${GPU_LIST[$((index % NUM_GPUS))]}
    echo "launching ${task} on GPU ${gpu}"
    CUDA_VISIBLE_DEVICES=${gpu} python "${EVAL_DIR}/eval.py" \
        --model_path "${MODEL_PATH}" \
        --input_file "${input_file}" \
        --output_dir "${OUTPUT_DIR}" \
        --task "${task}" \
        --max_tokens "${MAX_TOKENS}" \
        --batch_size "${BATCH_SIZE}" \
        "${EXTRA_ARGS[@]}" \
        > "${OUTPUT_DIR}/logs/${task}.log" 2>&1 &
    WAVE_PIDS+=("$!")
    WAVE_TASKS+=("${task}")

    index=$((index + 1))
    # One wave per pass over the GPU list: wait before reusing a device.
    if [ $((index % NUM_GPUS)) -eq 0 ]; then
        wait_wave
    fi
done
wait_wave

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "WARNING: these tasks failed: ${FAILED[*]}" >&2
    echo "         see ${OUTPUT_DIR}/logs/<task>.log" >&2
fi

# Collect the per-task summaries into one table, in TASKS order.
echo
OUTPUT_DIR="${OUTPUT_DIR}" TASKS="${TASKS}" python - <<'PY'
import json, os
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
summaries = {}
for path in output_dir.glob("*.summary.json"):
    summary = json.loads(path.read_text(encoding="utf-8"))
    summaries[summary.get("task", path.stem)] = summary

ordered = [t for t in os.environ["TASKS"].split() if t in summaries]
ordered += [t for t in sorted(summaries) if t not in ordered]
rows = [summaries[t] for t in ordered]
if not rows:
    raise SystemExit(f"no *.summary.json found in {output_dir}")

print("| Task | N | Accuracy |")
print("|---|---:|---:|")
for row in rows:
    print(f"| {row['task']} | {row['num_examples']} | {100 * row['accuracy']:.2f} |")
mean = sum(r["accuracy"] for r in rows) / len(rows)
print(f"| **Average** | | **{100 * mean:.2f}** |")
PY
