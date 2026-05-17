#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: RankMixer NS tokenizer (no ns_groups.json required) ----
# Runtime speed ablation options:
#   add --use_amp --amp_dtype bf16
#   optionally add --use_compile --compile_mode reduce-overhead
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --use_global_time_features \
    --use_dense_group_projector \
    --use_seq_position_embedding \
    --seq_position_bucket_mode log2 \
    --use_hstu_u_gate \
    --use_rankmixer_token_gate \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 0.25 \
    --lr_scheduler cosine \
    --lr_warmup_ratio 0.05 \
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


# --use_seq_recency_gate
# 只看时间 bucket，旧版本。

# bash

# --use_seq_position_gate
# 只看行为位置，新加的 pos-only ablation。

# bash

# --use_seq_content_time_pos_gate

# --use_final_ns_residual
# zero-init residual from final NS tokens into final representation.

# --use_target_din_branch
# zero-init DIN-style branch: item target attends to each sequence domain.
