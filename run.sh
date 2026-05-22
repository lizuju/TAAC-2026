#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- EDA: streaming full-data scan (prints report to platform logs) ----
# Run once on the platform, then set RUN_EDA=0 for subsequent training jobs.
# TRAIN_DATA_PATH is used when present; otherwise falls back to demo parquet.
if [ "${RUN_EDA:-0}" != "0" ]; then
    EDA_DATA_PATH="${EDA_DATA_PATH:-${TRAIN_DATA_PATH:-${SCRIPT_DIR}/docs/demo_1000.parquet}}"
    EDA_OUTPUT_DIR="${TRAIN_LOG_PATH:-${SCRIPT_DIR}/docs}"
    mkdir -p "${EDA_OUTPUT_DIR}"
    echo "========== Running PCVR EDA (streaming) =========="
    echo "EDA_DATA_PATH=${EDA_DATA_PATH}"
    echo "EDA_MAX_ROWS=${EDA_MAX_ROWS:-0}"
    echo "EDA_BATCH_SIZE=${EDA_BATCH_SIZE:-16384}"
    echo "EDA_UNIQUE_CAP=${EDA_UNIQUE_CAP:-200000}"
    echo "EDA_PROGRESS_EVERY=${EDA_PROGRESS_EVERY:-100000}"
    echo "EDA_TOP_K=${EDA_TOP_K:-40}"
    python3 -u "${SCRIPT_DIR}/eda.py" \
        --data "${EDA_DATA_PATH}" \
        --output "${EDA_OUTPUT_DIR}/eda_report.md" \
        --max-rows "${EDA_MAX_ROWS:-0}" \
        --batch-size "${EDA_BATCH_SIZE:-16384}" \
        --unique-cap "${EDA_UNIQUE_CAP:-200000}" \
        --progress-every "${EDA_PROGRESS_EVERY:-100000}" \
        --top-k "${EDA_TOP_K:-40}" \
        --all-files \
        --print-report
    echo "========== Finished PCVR EDA =========="
    echo "Tip: set RUN_EDA=0 on the next run to skip EDA and start training immediately."
fi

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
    --use_attr_hit_features \
    --eval_every_n_steps 2000 \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 0.25 \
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

# ---- Newly added single-variable knobs (默认全关) ----
# 想测谁就把对应那一组放进上面的 active python 调用，每轮只放一组。
#
# S3a: EMA 权重平均（在线维护 shadow，valid 用 EMA，best ckpt 直接是 EMA snapshot）
#      产物单一，比赛合规。decay 经验值 0.999；训练 step 多时可改 0.9999。
#      Shadow 在 ema_start_step 之后才开始累积（首次以当前权重为种子，无随机初始化污染）。
#      若每 epoch ≈ 3624 步，--ema_start_step 7000 可跳过前 2 轮不稳定阶段。
#     --use_ema --ema_decay 0.999
#     --use_ema --ema_decay 0.9999 --ema_start_step 7000
#
# S3b: SWA 简单等权平均（训练后期累加，结尾对比 best ckpt，更优则覆盖）
#      产物单一，比赛合规。swa_start_step 给个非零值跳过早期噪声。
#     --use_swa --swa_start_step 5000 --swa_freq 100
#
# A2: EDA 属性硬命中特征（6 对 candidate×sequence，每对出 hit_flag + log1p_count，共 12 维）
#     --use_attr_hit_features
#
# UE Pair Fusion: 把 user_int_feats_{62-66,89-91} 和 user_dense_feats_{62-66,89-91}
#                 显式做 per-pair gate 融合，加到 user_dense_tok 上（zero-init residual）；
#                 原 int/dense 中这些列在 RankMixer / DenseGroupProjector 路径里置零，
#                 避免双计数。89-91 走 log1p 变换。日志会出现 "UEPairFusion: N pairs active"。
#     --use_ue_pair_fusion
#
# S1: in-batch pairwise hinge ranking auxiliary loss
#     --use_pairwise_ranking_loss --pairwise_ranking_weight 0.1 --pairwise_ranking_margin 1.0
#
# A1a: RankMixer fid 随机置换（RankUp 思路）
#     --ns_fid_order_mode random --ns_fid_order_seed 42
#
# A1b: RankMixer fid 按 fid_idx 升序
#     --ns_fid_order_mode semantic
#
# S2: LoopCTR 风格共享 block + process supervision
#     --use_shared_block_loop --loop_num_loops 2 --loop_aux_loss_weight 0.3
#
# Raw-seq DIN: DIN attention 直接打在 encoder 之前的 raw token_emb 上
# 必须同时开 --use_target_din_branch 才有效
#     --use_target_din_branch --use_raw_seq_din
#
# Seq-time 12维连续特征：在现有 time_bucket embedding 之外，把每个历史行为的
# recency / day-phase / week-phase 等连续时间特征 zero-init residual 加到 seq token。
#     --use_seq_time_features_12
