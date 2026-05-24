#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: round 30 best single-checkpoint config ----
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --use_global_time_features \
    --use_dense_group_projector \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 0.25 \
    --eval_every_n_steps 2000 \
    --num_workers 8 \
    "$@"

# ---- Failed experiment: user sparse-dense pair residual (round 35) ----
# Adding --use_user_sparse_dense_pair_residual gave public AUC 0.819745, below round 30 best.

# ---- Failed experiment: target-aware query pooling (round 33) ----
# Adding --use_target_query_pool gave public AUC 0.818824, below round 30 best.

# ---- Failed experiment: GroupNSTokenizer driven by ns_groups.json (round 32) ----
# Public AUC 0.818765, below round 30 best. Kept only for reference.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --emb_skip_threshold 1000000 \
#     --use_global_time_features \
#     --use_dense_group_projector \
#     --loss_type focal \
#     --focal_alpha 0.25 \
#     --focal_gamma 0.25 \
#     --eval_every_n_steps 2000 \
#     --num_workers 8 \
#     "$@"
