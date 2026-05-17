# 官方 HyFormer 与当前推荐模型深度对照

本文档只做分析与实验设计，不代表当前 `run.sh` 已采用这些方向。后续实验默认遵守单模型、单推理流程规则，不使用 ensemble。

## 0. 结论先行

当前记录中最高 public AUC 是 `lzj` 第十八轮：

| 基线 | 配置含义 | public AUC | 备注 |
|---|---|---:|---|
| LZJ-18 | LZJ-15 训练后自动跑 seq truncation CDF 分析 | `0.830596` | 当前最高 public AUC |
| LZJ-15 | `global_time + dense_group_projector + focal` | `0.829808` | 最干净 dense group 强基线 |
| 当前 `tent-rec-chal/run.sh` | `seq_position_embedding + hstu_u_gate + rankmixer_token_gate + cosine` 混合配置 | 未证明 | 只能作为实验分支，不作为强基线 |

优先级判断：

| 优先级 | 方向 | 判断 |
|---|---|---|
| 高 | DIN/DIN-lite、hash skipped high-card seq fields、AdamW 参数分组、RoPE vs position embedding | 值得单变量复测 |
| 中 | DomainGate、SwiGLU FFN、RMSNorm、final NS residual | 有理论依据，但需要小心接入 |
| 低 | 更大 `d_model`、extra token、完整 IAT、多任务辅助 loss、复杂 gate 叠加 | 暂不优先 |
| 谨慎 | missing、int-dense 显式对齐、IAT-lite、大容量混合 | 训练 AUC 上升但 public 不跟随，不能叠加进 active 配置 |

## 1. 官方 HyFormer 代码解读

参考路径：`baseline/hyformer/hyformer/hyformer/models/`。

| 官方模块 | 官方代码做法 | 对推荐模型的启发 | 是否适合迁移 |
|---|---|---|---|
| `RMSNorm` | Transformer block 和 final norm 都用 RMSNorm | 比 LayerNorm 更轻，常用于大模型稳定训练 | 适合做可开关替换实验 |
| RoPE | attention 中 Q/K 经过 `RotaryPositionalEmbedding` | 让序列 token 带相对位置信息，不增加显式 position token | 适合和当前 position embedding 做单变量对照 |
| SwiGLU FFN | `w2(silu(w1(x)) * w3(x))` | FFN 容量更强，通常优于 GELU MLP | 适合替换 seq encoder / block FFN 做 ablation |
| Pre-norm residual | `x + attention(norm(x))`，`x + ffn(norm(x))` | 稳定深层堆叠 | 当前模型已有类似结构，重点是 norm 类型 |
| CLS pooling | `embeddings[:, 0]` 作为全局表达 | 分子任务天然有 CLS；推荐模型没有固定 CLS token | 不建议直接搬，当前 query output 更合理 |
| mask 切换 | generation 用 causal，prediction/mlm 用 bidirectional | 同一骨干支持不同任务 | 推荐当前 CVR 是判别任务，默认 non-causal 更合理 |
| 多任务 loss | LM/MLM/physchem/prediction 多头 | 可做辅助任务，但会改变训练目标 | 低优先级，比赛 public AUC 优先 |
| AdamW 参数分组 | 2D 参数 weight decay，bias/norm 不 decay，CUDA 下 fused AdamW | 比“所有 dense 参数同一 decay”更标准 | 高优先级低风险训练改造 |
| compile/AMP | trainer 支持 `torch.compile` 和 autocast | 主要提升速度，可能带来数值差异 | 先用于速度，不作为提分方向 |

不适合直接迁移的部分：

| 官方设计 | 原因 |
|---|---|
| 分子生成 LM head | 推荐任务不是 next-token 生成，不能直接用生成 loss |
| physchem head | 分子物化性质监督不适用于 PCVR |
| 固定 CLS 语义 | 当前模型的 Q tokens 已承担多域汇聚作用，硬加 CLS 可能重复 |

可迁移的最小实验：

```bash
# RoPE 单变量
--use_rope

# 如果实现 RMSNorm 开关后
--norm_type rmsnorm

# 如果实现 SwiGLU block FFN 后
--block_ffn_type swiglu
```

## 2. 当前 `tent-rec-chal` 架构审计

当前主模型大致数据流：

```text
1. user_int_feats -> user_ns
2. item_int_feats -> item_ns
3. user_dense_feats -> user_dense_tok
4. concat -> ns_tokens
5. 每路 seq sideinfo -> seq_tokens
6. query_generator(ns_tokens, seq_tokens) -> q_tokens
7. MultiSeqHyFormerBlock 堆叠
8. concat all q_tokens -> output_proj
9. optional final_ns / target_din residual
10. optional global time
11. classifier -> logits
```

### 2.1 NS token

当前默认使用 `RankMixerNSTokenizer`：

```bash
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
--num_queries 2
```

在 `rank_mixer_mode=full` 下，RankMixer 要求：

```text
d_model % T == 0
T = num_queries * num_sequences + num_ns
```

当前 `d_model=64`，`num_queries=2`，`num_sequences=4`，基础 `T=16`，正好满足 `64 % 16 == 0`。因此额外 token 很容易破坏约束，除非改 NS token 数、改 `d_model`，或切到 `ffn_only`。

### 2.2 Dense group projector

`DenseGroupProjector` 把 user dense 拆成四组：

| 组 | fid | 含义判断 |
|---|---|---|
| emb group 1 | `61` | 大 dense embedding，长度约 256 |
| emb group 2 | `87` | 大 dense embedding，长度约 320 |
| stat group | `62-66` | 与 int 同长度的统计/权重类数组 |
| rank/quantile group | `89-91` | 与 int 同长度的小向量，`91` 缺失较多 |

实现方式：

```text
每组 dense slice -> Linear(group_dim, d_model) -> LayerNorm
4 个 group token -> gate softmax -> weighted sum
输出仍是 1 个 user_dense token
```

这解释了 LZJ-15 的收益：它没有增加 token 数，不破坏 RankMixer 的 `T=16`，同时避免把语义差异很大的 dense 特征全部塞进一个大 Linear。

### 2.3 Seq token

当前每个 domain 的序列 token：

```text
sideinfo embeddings concat -> Linear -> GELU -> token_emb
if time buckets enabled:
    token_emb += time_embedding(time_bucket_ids)
optional:
    position embedding / gate / content-time-position gate
```

时间 bucket 来自 `dataset.py`：

```text
time_diff = current timestamp - sequence timestamp
time_bucket = searchsorted(BUCKET_BOUNDARIES, time_diff) + 1
```

注意：demo 中 `domain_d_seq_26` 明显是时间列且最新在前；其他 domain 的候选列不能简单按名字当真实 timestamp，因此 position 类模块要避免过度假设所有 domain 时间列同质。

### 2.4 Query generation 与 query decoding

当前不是一个 query 查询所有序列，而是每个 domain 有自己的 query：

```text
MultiSeqQueryGenerator:
    ns_tokens + mean_pool(seq_i) -> q_i

MultiSeqHyFormerBlock:
    seq_i 先做 sequence encoder
    q_i cross-attend seq_i
```

这已经有 DIN 的一部分思想：query 会根据当前样本信息去读历史。但它不是标准 DIN，因为 query 是模型生成的抽象 token，而不是 item target 直接对历史行为打分。

### 2.5 Output head

当前核心输出仍然主要来自 query：

```text
all_q -> output_proj -> classifier
```

主分支新增过：

| 模块 | 做法 | 风险 |
|---|---|---|
| `use_final_ns_residual` | `curr_ns.mean()` zero-init residual 加回 output | 低风险，修复 final NS 未直接进 head |
| `use_target_din_branch` | final item-side NS 对 final seq 做 DIN-style pooling | 更贴近推荐逻辑，但比 lzj 的 DIN-lite 更重 |
| `use_hstu_u_gate` | 在 block 内做局部门控 | 不是完整 HSTU，只能视为 HSTU-inspired gate |
| `use_rankmixer_token_gate` | 对 RankMixer token 输出做 gate | 可能提升表达，也可能叠加过多 gate |

## 3. `tent-rec-chal` vs `lzj` 差异表

| 模块 | `tent-rec-chal` | `lzj` | 判断 |
|---|---|---|---|
| Dense group | 有，四组 gate 融合，保持 1 token | 有，基本一致 | LZJ-15 已证明有效，应保留 |
| Missing indicators | 有 | 有 | LZJ-16 public 掉分，谨慎 |
| Dense stat log1p | 有 | 有 | LZJ-17 低于 LZJ-15，暂不采用 |
| DIN | `use_target_din_branch`，final item NS 查询 final seq | `use_din_lite`，原始 item NS 查询原始 seq | 两者实现不同，优先复测 lzj 的轻量版 |
| Position embedding | 主分支有 `use_seq_position_embedding` | 无 | 需与 RoPE 做单变量对照 |
| Position gate | 主分支有 `use_seq_position_gate` | 无 | gate 类方向需要谨慎，容易过拟合 |
| Content-time-position gate | 主分支有 | 无 | 比 time-only 合理，但未有 public 证明 |
| HSTU U gate | 主分支有 | 无 | 不是完整 HSTU，属于局部门控实验 |
| RankMixer token gate | 主分支有 | 无 | 未证明，当前 active 混入后不适合作为基线 |
| AMP / compile | 主分支 CLI 支持 | lzj infer 有相关支持，训练 CLI 取决于分支版本 | 优先作为速度优化，不作为提分结论 |
| LR scheduler | 两边都有 cosine 相关实现 | LZJ-21 cosine public 掉分 | 不应混入结构实验 |
| CDF 分析 | 主分支记录有结果 | lzj 有 `seq_truncation_ablation_cdf.py` | LZJ-18 是当前最高分来源 |
| Hash item id | 主分支无 lzj 该选项 | lzj 有 `use_hashed_item_id` | raw item_id hash 已失败，但 hash skipped seq field 仍可另测 |

当前 active 配置判断：

| 分支 | active run.sh | 是否可当强基线 |
|---|---|---|
| `tent-rec-chal` | dense group + position embedding + HSTU U gate + RankMixer token gate + cosine | 否，变量过多 |
| `lzj` | dense group + DIN-lite | 否，DIN-lite 尚未在记录中形成 public 结论 |
| LZJ-15 | global time + dense group + focal | 是，干净 dense group 基线 |
| LZJ-18 | LZJ-15 + 训练后 CDF 分析流程 | 是，当前最高 public |

## 4. 论文库主题索引

| 论文方向 | 可落地点 | 当前实现状态 | 建议 |
|---|---|---|---|
| HyFormer | 分离 sequence modeling 与 feature interaction，用 Q tokens 汇聚多域历史 | 当前主模型核心已是 HyFormer-style | 保持骨干，不频繁大改 |
| OneTrans | 用统一 Transformer 同时做序列和特征交互 | 当前模型仍是 Q + seq 分离式 | 可参考，但不建议短期重构 |
| InterFormer | 异构特征交互，强调不同 field/domain 的交互方式 | dense group、DomainGate 与其方向接近 | 中优先级做 DomainGate |
| HSTU | 行为序列建模、U gate、target/history 动态交互 | `use_hstu_u_gate` 只是局部模拟 | 不要把它当完整 HSTU |
| ULTRA-HSTU | 时间/位置近邻行为更重要，但内容仍关键 | position embedding/gate、RoPE 相关 | 优先做 RoPE vs position embedding |
| RankMixer | 高效 token mixing 替代昂贵 self-attention | 当前有 RankMixerBlock，但缺少专家/稀疏激活核心 | 保持，专家模式暂不优先 |
| RankUp | 排序模型容量与排序目标优化 | 当前 focal loss 已是目标侧调优 | 可作为 loss/容量参考，不急 |
| TokenFormer / Multi-Field TokenFormer | field token 化、缓解 field 纠缠和表示坍缩 | dense group 最接近该思想 | 继续围绕 field group 做低风险实验 |
| IAT | 压缩/适配两阶段，降低实例冗余 | IAT-lite public 不佳 | 暂停，除非单变量调 scale/维度 |
| LoopCTR | 循环深度或迭代特征交互 | 当前没有完整实现 | 低优先级 |
| LONGER | 长序列效率与截断策略 | CDF 分析已体现该方向 | 优先保留 CDF 诊断，而非盲目加长 |
| Scaling / Large Foundation | 扩展模型、数据、计算规律 | d_model=128 已失败 | 不优先扩容 |

## 5. 数据诊断与历史实验复盘

### 5.1 demo 数据统计结论

基于 `docs/demo_1000.parquet` 的非破坏性统计：

| 项 | 观察 |
|---|---|
| 样本数 | 1000 行，120 列 |
| `user_dense_feats_61` | 长度均值约 255.49，最大 256，空/全零约 0.2% |
| `user_dense_feats_87` | 长度均值约 315.20，最大 320，空/全零约 1.5% |
| `user_dense_feats_62-66` | 与对应 `user_int_feats_62-66` 长度 100% 对齐 |
| `user_dense_feats_89-91` | 与对应 `user_int_feats_89-91` 长度 100% 对齐 |
| `user_dense_feats_91` | 空/全零约 45%，缺失模式明显 |
| seq length | 四个 domain 都有长尾，`seq_d` p50 约 1035，max 3951 |
| `domain_d_seq_26` | 非空样本中 100% 呈现非递增时间，符合最新行为在前 |
| 其他 domain 候选列 | 不稳定，不应简单当真实时间列解释 |

### 5.2 高基数字段 skip

历史日志中：

```text
emb_skip_threshold=1000000: seq_b skipped 1/13 features
emb_skip_threshold=1000000: seq_c skipped 3/11 features
```

这说明当前模型为了控制 embedding 内存，直接丢掉了一些高基数字段。raw item_id hash 在 LZJ-25 失败，不代表 hash skipped sequence fields 一定失败，因为两者信息来源不同：

| 方向 | 已测结果 | 结论 |
|---|---|---|
| hash raw `item_id` | LZJ-25 public `0.825602` | 不采用 |
| hash skipped high-card seq fields | 未单测 | 仍值得高优先级测试 |

### 5.3 有效方向

| 方向 | 证据 | 结论 |
|---|---|---|
| global time | 第六到第十轮逐步提升 | 明确有效 |
| focal `alpha=0.25,gamma=0.25` | 第十轮 public `0.825397` | 明确有效 |
| dense group projector | LZJ-15 public `0.829808` | 明确有效 |
| CDF 分析流程 | LZJ-18 public `0.830596` | 当前最高分来源 |

### 5.4 无效或谨慎方向

| 方向 | 证据 | 结论 |
|---|---|---|
| global day bucket | public 明显掉分 | 不采用 |
| global seq len features | public 掉到 `0.817616` 附近 | 不采用 |
| missing indicators | LZJ-16 public `0.822428` | 不采用，除非重新单变量复测 |
| dense stat log1p | LZJ-17 public `0.829444`，低于 LZJ-15 | 不采用 |
| warmup/cosine | LZJ-21 public `0.826405` | 不混入结构实验 |
| int-dense pair MLP | 主分支第 24 轮 public `0.819331` | 当前接入方式不采用 |
| IAT seq compression | 主分支第 25 轮 public `0.821499` | 暂停 |
| d_model=128 + extra token | 主分支第 26 轮 public `0.820042`，推理慢 | 暂停 |

### 5.5 混杂结论

以下实验不能直接得出单模块结论：

| 组合 | 问题 |
|---|---|
| `dense_group + missing + seq_len` | `seq_len` 已是负优化，会污染 dense/missing 判断 |
| `time_order + dense_group + missing` | split strategy 和特征同时变化 |
| `dense_group + int-dense + missing + cosine` | 变量过多，训练 AUC 高但 public 掉分 |
| 当前 active `position + hstu + rankmixer gate + cosine` | 无法判断单模块收益 |

## 6. 下一轮实验路线

原则：

```text
每轮只加一个变量。
默认同时对照 LZJ-18 最高分和 LZJ-15 干净 dense group。
public AUC 优先，训练 AUC 只做辅助。
```

### 6.1 高优先级

#### A. DIN-lite / target DIN 单变量

理论依据：DIN 的核心是“目标 item 激活相关历史行为”。当前 HyFormer query 是抽象 query，不等价于 item target 直接读历史。

代码落点：

| 分支 | 开关 | 特点 |
|---|---|---|
| `lzj` | `--use_din_lite` | 轻量，item NS 对原始 seq 做 target-aware pooling |
| `tent-rec-chal` | `--use_target_din_branch` | 更重，final item NS 对 final seq 做 pooling |

风险：DIN branch 容易和 HyFormer cross-attention 重复，需要 zero-init residual，不能同时叠加其他新 gate。

推荐最小配置：

```bash
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --use_global_time_features \
    --use_dense_group_projector \
    --use_din_lite \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 0.25 \
    --num_workers 8 \
    "$@"
```

主分支对照：

```bash
--use_target_din_branch
```

不要同时加：

```bash
--use_seq_position_embedding
--use_hstu_u_gate
--use_rankmixer_token_gate
--lr_scheduler cosine
```

#### B. Hash skipped high-cardinality sequence fields

理论依据：`emb_skip_threshold=1000000` 下 `seq_b/seq_c` 有高基数字段被直接丢掉，可能损失关键 item/action 信息。TokenFormer 的 field 表示思想也支持保留字段身份，而不是直接丢弃。

代码落点：`model.py` / `dataset.py` 的 sequence embedding 路径；对被 skip 的高基数字段使用 hash bucket embedding，而不是输出零向量。

风险：raw item_id hash 已失败，说明 hash 容易过拟合；本方向必须只 hash 被 skip 的 seq sideinfo，不要 hash 当前 item_id。

推荐最小配置：

```bash
--use_hashed_skipped_seq_fields \
--seq_hash_buckets 524288
```

该开关尚需实现。实验时只在 LZJ-15 基线之上增加它。

#### C. AdamW 参数分组

理论依据：官方 HyFormer 将 2D 权重 decay，bias/norm 不 decay；当前推荐模型 dense AdamW 可以更细分，降低 norm/bias 被 decay 的副作用。

代码落点：`trainer.py` dense optimizer 构造。

风险：收益通常小，不应期待大幅提分；需要确保 sparse Adagrad 不受影响。

推荐最小配置：

```bash
--adamw_param_groups standard
```

该开关尚需实现。默认保持旧行为，显式开启后只影响 dense optimizer。

#### D. RoPE vs position embedding

理论依据：ULTRA-HSTU 强调时间/位置近邻，但 gate 会直接缩放 token；RoPE 更像在 attention 中提供相对位置关系，风险更低。

代码落点：当前已有 `--use_rope` 和 `--use_seq_position_embedding`。

推荐两组单变量：

```bash
# RoPE only
--use_rope
```

```bash
# position embedding only
--use_seq_position_embedding \
--seq_position_bucket_mode log2
```

不要同时加 HSTU U gate、RankMixer token gate 或 LR cosine。

### 6.2 中优先级

#### E. DomainGate

理论依据：不同 domain 信噪比不同，某些 domain 对 CVR 贡献低。DomainGate 让 NS context 动态调节 domain summary。

代码落点：`_run_multi_seq_blocks` 后，用每个 domain 的 masked mean summary 生成 domain 权重，再 zero-init residual 加回 output 或 curr_ns。

风险：如果 gate 只学到 public split 偏差，可能训练 AUC 上升但 public 不跟随。

推荐最小配置：

```bash
--use_domain_gate
```

#### F. SwiGLU FFN

理论依据：官方 HyFormer 使用 SwiGLU，表达能力强于普通 GELU FFN。

代码落点：`RankMixerBlock` FFN 或 `MultiSeqHyFormerBlock` shared FFN。

风险：参数略增，可能推理变慢。

推荐最小配置：

```bash
--ffn_type swiglu
```

#### G. RMSNorm

理论依据：官方 HyFormer 使用 RMSNorm，减少均值归一化，常见于大模型。

代码落点：当前 `LayerNorm` 可做统一封装，支持 `layernorm/rmsnorm`。

风险：全局替换会影响 checkpoint shape 兼容和训练动态，应只在新实验中开启。

推荐最小配置：

```bash
--norm_type rmsnorm
```

#### H. Final NS residual

理论依据：当前最终输出主要来自 query，`curr_ns` 虽在 block 内更新，但 final head 不一定直接使用。zero-init residual 风险低。

代码落点：主分支已有 `--use_final_ns_residual`。

推荐最小配置：

```bash
--use_final_ns_residual
```

### 6.3 低优先级或暂停

| 方向 | 原因 |
|---|---|
| `d_model=128` / extra token | 已测 public 不佳且推理变慢 |
| 完整 IAT | IAT-lite 已不佳，实现完整两阶段成本高 |
| 多任务辅助 loss | 改训练目标，容易和比赛目标不一致 |
| LoopCTR 多出口 | 增加复杂度，public 风险高 |
| 多个 gate 叠加 | 训练 AUC 容易虚高，解释性变差 |
| RankMixer 专家模式 | 当前模型并未实现论文核心稀疏专家，短期改造风险高 |

## 7. 推荐执行顺序

建议后续按以下顺序推进：

1. 先固定并复现 `LZJ-15` 和 `LZJ-18`，确认代码、推理流程和记录一致。
2. 单测 `use_din_lite`，不要叠加 position/gate/cosine。
3. 单测 `use_target_din_branch`，和 `use_din_lite` 比较。
4. 单测 `--use_rope`。
5. 单测 `--use_seq_position_embedding --seq_position_bucket_mode log2`。
6. 如果 RoPE/position 有任一正向，再考虑组合；否则停止时间/位置方向。
7. 实现并单测 hash skipped high-card seq fields。
8. 实现并单测 AdamW 参数分组。
9. 中优先级只在以上方向无收益或稳定后再做。

## 8. 采用与回滚标准

| 指标 | 决策方式 |
|---|---|
| public AUC | 第一决策依据 |
| 训练 AUC | 只辅助判断，不单独采用 |
| logloss | 越小越好，但不优先于 public AUC |
| 推理时间 | 只在接近超时或 AUC 持平时参与 |
| 单次随机波动 | 如果差距小于约 `0.0005`，应重跑或记录为不确定 |

如果一个方向出现以下模式，应标记为“本地虚高风险”：

```text
训练 AUC 明显升高
public AUC 明显下降
推理更慢或模块更多
```

当前已出现该模式的方向包括 int-dense 显式对齐、missing 叠加、IAT-lite 和大容量混合实验。
