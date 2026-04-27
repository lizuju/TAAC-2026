#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

dump_runtime_state() {
    echo
    echo "===== Runtime diagnostics ====="
    date || true
    echo "HOSTNAME: ${HOSTNAME:-}"
    echo "PWD: $(pwd)"
    echo "SCRIPT_DIR: ${SCRIPT_DIR}"
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-}"
    echo "TRAIN_DATA_PATH: ${TRAIN_DATA_PATH:-}"
    echo "TRAIN_CKPT_PATH: ${TRAIN_CKPT_PATH:-}"
    echo "TRAIN_LOG_PATH: ${TRAIN_LOG_PATH:-}"
    echo "TRAIN_TF_EVENTS_PATH: ${TRAIN_TF_EVENTS_PATH:-}"
    echo
    echo "===== nvidia-smi ====="
    nvidia-smi || true
    echo
    echo "===== nvidia-smi compute apps ====="
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
    echo
}

on_exit() {
    status=$?
    if [ "$status" -ne 0 ]; then
        echo "Training command failed with exit code ${status}; dumping final runtime state."
        dump_runtime_state
    fi
    exit "$status"
}
trap on_exit EXIT

dump_runtime_state

# ---- Active config: RankMixer NS tokenizer (no ns_groups.json required) ----
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# With d_model=64 and num_ns=12 (7 user_int + 1 user_dense + 4 item_int),
# only num_queries=1 satisfies d_model % T == 0 (T = num_queries*4 + num_ns).
# To switch, comment out the block above and uncomment the block below.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --emb_skip_threshold 1000000 \
#     --num_workers 8 \
#     "$@"
