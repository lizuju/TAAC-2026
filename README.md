# 腾讯广告算法大赛 UNI-REC 赛道技术报告

## 方案概览

本项目面向 Tencent UNI-REC Challenge 的广告推荐排序任务，目标是在匿名化用户行为序列、用户特征和 item 特征上预测目标转化行为。当前方案以 `PCVRHyFormer` 为主体模型，统一建模多域行为序列和非序列多字段特征，并通过逐轮单变量实验优化 public AUC。

最高已验证提交为第三十轮：

| 指标 | 数值 |
| --- | ---: |
| 训练后 AUC | `0.867879` |
| 推理后 public AUC | `0.830964` |
| 推理时间 | `403.25s` |

实验采用标准以 public AUC 为准。推理时间只作为运行记录保留，不参与普通轮次的取舍判断；只有出现平台超时、任务失败或明显无法完成推理时，才把时间作为风险处理。

相对第一轮 best baseline `0.812437`，public AUC 提升 `+0.018527`。相对第十五轮 best `0.829808`，第三十轮继续提升 `+0.001156`。相对第十八轮 best `0.830596`，第三十轮继续提升 `+0.000368`。

第十六轮在第十五轮基础上只增加 `--use_missing_indicators`，用于显式建模缺失值模式。该轮 public AUC 为 `0.822428`，低于第十五轮，因此不采用。第十七轮在第十五轮基础上只增加 `--use_dense_stat_log1p`，用于压缩 `user_dense_feats_62-66` 的大尺度统计值，public AUC 为 `0.829444`，也低于第十五轮，因此不采用。第十八轮是专门分析提交：训练第十五轮 best 后自动运行模型消融 CDF 工具，同时本次提交 public AUC 达到新的 best。第十九轮按 CDF 推荐只把 `seq_c` 截断长度从 `512` 改为 `256`，public AUC 降到 `0.826961`，因此不采用。第二十轮只测试全局时间特征降权，public AUC 降到 `0.826417`，因此也不采用。第二十一轮只测试 dense AdamW 的 warmup + cosine 调度，public AUC 降到 `0.826405`，因此不采用。第二十二轮只测试将 `focal_alpha` 从 `0.25` 降到 `0.20`，public AUC 降到 `0.827277`，因此不采用。第二十三轮只测试删除高缺失 scalar int 特征，public AUC 降到 `0.825135`，因此不采用。第二十四轮直接重跑第十八轮 best，public AUC 为 `0.829233`，低于第十八轮，因此不覆盖最高分。第二十五轮只新增 hashed raw `item_id` 特征，public AUC 降到 `0.825602`，因此不采用。第二十六轮只新增 DIN-lite target-aware pooling，public AUC 降到 `0.824098`，因此不采用。第二十七轮只新增 skipped sequence hash embedding，public AUC 降到 `0.822743`，因此不采用。第二十八轮只新增 user dense wide logit 分支，public AUC 降到 `0.826948`，因此不采用。第二十九轮只改 `--seed 2024`，public AUC 降到 `0.815106`，因此不采用。第三十轮只新增 `--eval_every_n_steps 2000`，public AUC 达到 `0.830964`，成为当前最高已验证提交。第三十一轮把 `--eval_every_n_steps` 从 `2000` 调到 `1000`，public AUC 为 `0.830387`，低于第三十轮，因此不采用。第三十二轮从第三十轮 best 切到 `GroupNSTokenizer + ns_groups.json + num_queries=1`，public AUC 降到 `0.818765`，因此不采用。第三十三轮只新增 `--use_target_query_pool`，public AUC 降到 `0.818824`，因此不采用。第三十四轮 2-checkpoint 推理平均因最终轮禁止集成规则不提交。第三十五轮只新增 `--use_user_sparse_dense_pair_residual`，public AUC 降到 `0.819745`，因此不采用。

## 当前最高分配置

第三十轮最高分配置如下：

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
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 0.25 \
    --eval_every_n_steps 2000 \
    --num_workers 8 \
    "$@"
```

该配置是第三十轮最高已验证配置，只在第十八轮 best 上新增 `--eval_every_n_steps 2000`。后续实验不要叠加已验证掉分的 `valid_ratio=0.05`、`user_ns_tokens=4/item_ns_tokens=3`、`lr=0.0002`、`reinit_cardinality_threshold=100000`、`use_global_day_bucket`、`use_global_seq_len_features`、`use_missing_indicators`、`use_dense_stat_log1p`、`seq_c=256`、`global_time_scale=0.5`、`lr_scheduler=cosine`、`focal_alpha=0.20`、`drop_high_missing_scalar_ints`、`use_hashed_item_id`、`use_din_lite`、`use_seq_hash_embeddings`、`use_user_dense_wide_logit`、`seed=2024`、`eval_every_n_steps=1000`、`GroupNSTokenizer/ns_groups_json/num_queries=1`、`use_target_query_pool` 等参数，也不改 batch size 或 dense 分组结构。

当前 `run.sh` 已恢复第三十轮最高已验证配置。第三十五轮 `--use_user_sparse_dense_pair_residual` 虽然保持单模型、单 checkpoint、单推理流程，但 public AUC 明显低于第三十轮，因此不作为最终方案。

## 模型结构

整体模型由三部分组成：

1. 非序列特征 token 化：用户和 item 的稀疏特征通过 `RankMixerNSTokenizer` 转为 non-sequence tokens。
2. 多域行为序列编码：`seq_a`、`seq_b`、`seq_c`、`seq_d` 分别编码后进入统一 backbone。
3. 多序列融合与分类：`MultiSeqQueryGenerator` 生成 query tokens，经过 `MultiSeqHyFormerBlock` 融合序列和非序列信息，最终输出二分类 logit。

非序列 token 数量保持稳定：

- user sparse tokens：`5`
- item sparse tokens：`2`
- user dense token：`1`
- item dense token：当前无有效 dense token

`num_queries=2` 时，整体 token 数满足 `d_model=64` 下的 RankMixer 约束。

## 关键优化

### 1. 全局时间特征

第六轮加入 `--use_global_time_features` 后，public AUC 从第一轮 best `0.812437` 提升到 `0.818828`。

实现方式：

- 从当前样本 `timestamp` 构造日周期和周周期特征。
- 使用 `sin/cos` 编码周期相位。
- 通过小型投影层加到最终表示上。

具体特征为：

```text
sin(day_phase)
cos(day_phase)
sin(week_phase)
cos(week_phase)
```

这个改动有效的原因是：测试集与训练集存在时间分布差异，单纯依赖行为序列内部 time bucket 不足以表达当前样本所在的全局时间位置。

### 2. Focal Loss

第八到第十轮围绕 focal loss 做单变量实验，最终采用：

```bash
--loss_type focal
--focal_alpha 0.25
--focal_gamma 0.25
```

实验结论：

| 配置 | public AUC | 结论 |
| --- | ---: | --- |
| `gamma=1.0` | `0.821567` | 相比时间特征继续提升 |
| `gamma=0.5` | `0.823347` | 继续提升 |
| `gamma=0.25` | `0.825397` | 第十轮 best |
| `gamma=0.1` | `0.819400` | 过低，掉分 |
| `gamma=0.30` | `0.821982` | 低于 `0.25` |

最终选择 `gamma=0.25`，说明当前数据需要较温和的难样本聚焦；过强或过弱都会降低 public AUC。

### 3. User Dense 分组建模

第十五轮加入 `--use_dense_group_projector` 后，public AUC 从第十轮 `0.825397` 提升到 `0.829808`，曾是阶段最高分，并成为后续实验的核心基线。

原始做法是把所有 `user_dense_feats` 拼成一个大向量后直接投影：

```text
所有 user_dense_feats -> Linear -> 1 个 user_dense token
```

官方 demo 数据显示，user dense 特征内部语义和数值尺度差异明显：

| 分组 | 字段 | 形态 |
| --- | --- | --- |
| embedding 组 1 | `user_dense_feats_61` | 固定长度 embedding 类向量 |
| embedding 组 2 | `user_dense_feats_87` | 固定长度 embedding / 稀疏化向量 |
| 对齐统计组 | `user_dense_feats_62-66` | 与 `user_int_feats_62-66` 逐元素对齐的统计量 |
| 固定分数组 | `user_dense_feats_89-91` | 与 `user_int_feats_89-91` 对齐的固定长度分数或 embedding |

因此最终改为：

```text
dense 61    -> 单独 projector
dense 87    -> 单独 projector
dense 62-66 -> 单独 projector
dense 89-91 -> 单独 projector
多个 group token -> gate 加权融合 -> 仍输出 1 个 user_dense token
```

这个改动不新增 RankMixer token，不改变 `d_model % T` 约束，只是在 dense token 内部补充分组归纳偏置，避免 embedding 类特征和大尺度统计类特征在同一个 Linear 中互相污染。

### 4. Dense 统计特征 log1p 尺度压缩（未采用）

第十七轮测试了 `--use_dense_stat_log1p`。这个改动继续沿第十五轮成功的 dense 特征方向优化，只处理 `user_dense_feats_62-66`。

官方 demo 显示：

- `user_dense_feats_61` 和 `user_dense_feats_87` 更像 embedding 类向量。
- `user_dense_feats_89-91` 更像固定长度分数或 embedding。
- `user_dense_feats_62-66` 是正数统计量，最大值可到千万级，和其他 dense 组尺度差异很大。

第十五轮已经把 dense 分成语义组，但 `62-66` 组内部仍然是原始大尺度统计值直接进入 Linear。因此第十七轮只做一件事：

```text
user_dense_feats_62-66 -> clamp(min=0) -> log1p -> dense group projector
```

这个处理不新增 token，不改变 dense group projector 的结构，也不改变 RankMixer 的 `d_model % T` 约束。目标是降低极端统计值对 Linear 投影的主导，让模型更稳定地学习统计强度。

实验结果：

| 轮次 | 训练后 AUC | public AUC | 推理时间(s) | 结论 |
| --- | ---: | ---: | ---: | --- |
| 17 | `0.868440` | `0.829444` | `267.49` | 低于第十五轮 `0.829808`，不采用 |

第十七轮 public AUC 比第十五轮低 `0.000364`，因此最终提交配置不启用该开关。

### 5. 缺失值指示特征（未采用）

第十六轮测试了 `--use_missing_indicators`。这个改动来自官方 demo 的字段观察：多个 user/item int 字段和 user dense 字段缺失率较高，但原始 dataset 会把 `null`、`-1`、空列表和 padding 都压成 `0`，模型无法区分“字段真的缺失”和“字段存在但为空或未知”。

本轮新增三组 0/1 指示：

| 指示特征 | 粒度 | 判定方式 |
| --- | --- | --- |
| `user_int_missing_feats` | 每个 user int 字段 1 bit | scalar int 中 `null` 或 `<=0`；list int 中空列表、null、或没有正值 |
| `item_int_missing_feats` | 每个 item int 字段 1 bit | scalar/list 规则同 user int |
| `user_dense_missing_feats` | 每个 user dense 字段 1 bit | dense list 为 null 或空列表；向量中合法的 0 不判为缺失 |

模型侧不新增 token，而是把缺失指示投影后加回已有 token：

```text
user_int_missing_feats  -> projector -> 加到 user NS tokens
item_int_missing_feats  -> projector -> 加到 item NS tokens
user_dense_missing_feats -> projector -> 加到 user dense token
```

这个设计继续保持 RankMixer token 数不变，不改变 `d_model % T` 约束。它的目标是补充冷启动、字段覆盖不足、匿名特征缺省等模式信息。

实验结果：

| 轮次 | 训练后 AUC | public AUC | 推理时间(s) | 结论 |
| --- | ---: | ---: | ---: | --- |
| 16 | `0.866466` | `0.822428` | `186.53` | 低于第十五轮 `0.829808`，不采用 |

第十六轮 public AUC 低于当前 best，说明这个缺失指示建模方式没有带来有效泛化收益。最终提交配置不启用该开关。

### 6. 序列截断长度 CDF 分析（专门分析提交）

第十八轮新增 `seq_truncation_ablation_cdf.py`，并由 `run.sh` 在训练结束后自动运行。它用于在不重新训练的前提下，用本次训练产出的 best checkpoint 对 `seq_max_lens` 做单 domain 消融。

当前训练默认序列截断为：

```text
seq_a:256,seq_b:256,seq_c:512,seq_d:512
```

工具会在 validation tail 上评估每个 domain 的候选长度：

| domain | 候选长度 |
| --- | --- |
| `seq_a` | `64,128,256,384,512` |
| `seq_b` | `64,128,256,384,512` |
| `seq_c` | `128,256,512,768,1024` |
| `seq_d` | `128,256,512,768,1024` |

每次只改一个 domain，其余 domain 保持 baseline。工具输出 valid AUC、logloss、delta，以及基于 logloss improvement 的 CDF，并只在存在 `auc_delta > 0` 的候选时推荐下一轮单变量 `--seq_max_lens` 配置。本轮自动分析使用 `--max_batches 50` 控制额外耗时。

第十八轮分析结果：

```text
baseline valid_auc=0.869451 valid_logloss=0.241549 rows=11759
Recommendation: Change only seq_c to 256
Next run.sh candidate:
--seq_max_lens seq_a:256,seq_b:256,seq_c:256,seq_d:512 \
```

第十八轮提交本身 public AUC 为 `0.830596`，成为新的最高已验证提交。第十九轮按推荐只增加上述 `--seq_max_lens`，但 public AUC 降到 `0.826961`，说明这次轻量 valid CDF 推荐没有迁移到线上 public，最终不采用。

## 主要实验记录

| 轮次 | 改动 | 训练后 AUC | public AUC | 推理时间(s) | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | RankMixer baseline：`user_ns=5,item_ns=2,num_queries=2` | `0.862` | `0.812437` | `226.32` | 初始 best |
| 6 | 增加全局时间特征 | `0.86466` | `0.818828` | `218.11` | 有效 |
| 8 | 增加 focal loss，`alpha=0.25,gamma=1.0` | `0.863946` | `0.821567` | `307.12` | 有效 |
| 9 | `gamma=0.5` | `0.86437` | `0.823347` | `290.36` | 有效 |
| 10 | `gamma=0.25` | `0.864323` | `0.825397` | `316.59` | 曾是 best |
| 14 | `alpha=0.30,gamma=0.25` | `0.86485` | `0.824903` | `404.22` | 接近但低于第十轮 |
| 15 | 增加 dense 分组 projector | `0.868160` | `0.829808` | `337.95` | 曾是 best |
| 16 | 增加缺失值指示特征 | `0.866466` | `0.822428` | `186.53` | 低于第十五轮，不采用 |
| 17 | 增加 dense 统计 log1p | `0.868440` | `0.829444` | `267.49` | 低于第十五轮，不采用 |
| 18 | 训练后自动跑模型消融 CDF 分析 | `0.86788` | `0.830596` | `205.4` | 曾是 best |
| 19 | CDF 推荐 `seq_c` 截断到 256 | `0.86777` | `0.826961` | `263.25` | 低于第十八轮，不采用 |
| 20 | 全局时间特征降权到 `0.5` | `0.86799` | `0.826417` | `345.77` | 低于第十八轮，不采用 |
| 21 | Dense AdamW warmup + cosine | `0.868498` | `0.826405` | `370.63` | 低于第十八轮，不采用 |
| 22 | `focal_alpha=0.20` | `0.868014` | `0.827277` | `349.26` | 低于第十八轮，不采用 |
| 23 | 删除高缺失 scalar int 特征 | `0.86684` | `0.825135` | `309.91` | 低于第十八轮，不采用 |
| 24 | 重跑第十八轮 best | `0.868178` | `0.829233` | `164.64` | 低于第十八轮，不覆盖最高分 |
| 25 | hashed raw `item_id` | `0.86905` | `0.825602` | `346.04` | 低于第十八轮，不采用 |
| 26 | DIN-lite target-aware pooling | `0.868024` | `0.824098` | `148.85` | 低于第十八轮，不采用 |
| 27 | skipped sequence hash embedding | `0.867848` | `0.822743` | `402.15` | 低于第十八轮，不采用 |
| 28 | user dense wide logit | `0.867358` | `0.826948` | `299.26` | 低于第十八轮，不采用 |
| 29 | seed 2024 重跑第十八轮 best | `0.866764` | `0.815106` | `297.51` | 低于第十八轮，不采用 |
| 30 | step-level validation 2000 | `0.867879` | `0.830964` | `403.25` | 当前 best |
| 31 | step-level validation 1000 | `0.867861` | `0.830387` | `321.18` | 低于第三十轮，不采用 |
| 32 | GroupNSTokenizer + `ns_groups.json` | `0.867248` | `0.818765` | `271.86` | 低于第三十轮，不采用 |
| 33 | target-aware query pooling | `0.867378` | `0.818824` | `259.07` | 低于第三十轮，不采用 |
| 34 | 2-checkpoint inference ensemble | 未提交 | 未提交 | 未提交 | 最终轮禁止多 checkpoint 组合预测，不采用 |
| 35 | user sparse-dense pair residual | `0.86174` | `0.819745` | `323.9` | 低于第三十轮，不采用 |

已验证但不采用的方向：

- `--valid_ratio 0.05`：public AUC 降到 `0.807`。
- `--user_ns_tokens 4 --item_ns_tokens 3`：public AUC 为 `0.809839`。
- `--lr 0.0002`：public AUC 为 `0.811631`。
- `--reinit_cardinality_threshold 100000`：public AUC 为 `0.797715`。
- `--use_global_day_bucket`：public AUC 为 `0.808137`。
- `--use_global_seq_len_features`：public AUC 为 `0.817616`。
- `--use_missing_indicators`：public AUC 为 `0.822428`，明显低于第十五轮。
- `--use_dense_stat_log1p`：public AUC 为 `0.829444`，略低于第十五轮。
- `--seq_max_lens seq_a:256,seq_b:256,seq_c:256,seq_d:512`：public AUC 为 `0.826961`，低于第十八轮。
- `--global_time_scale 0.5`：public AUC 为 `0.826417`，低于第十八轮。
- `--lr_scheduler cosine --lr_warmup_ratio 0.05`：public AUC 为 `0.826405`，低于第十八轮。
- `--focal_alpha 0.20`：public AUC 为 `0.827277`，低于第十八轮。
- `--drop_high_missing_scalar_ints`：public AUC 为 `0.825135`，低于第十八轮。
- `--use_hashed_item_id --item_id_hash_buckets 524288`：public AUC 为 `0.825602`，低于第十八轮。
- `--use_din_lite`：public AUC 为 `0.824098`，低于第十八轮。
- `--use_seq_hash_embeddings --seq_hash_buckets 262144`：public AUC 为 `0.822743`，低于第十八轮。
- `--use_user_dense_wide_logit`：public AUC 为 `0.826948`，低于第十八轮。
- `--use_target_query_pool`：public AUC 为 `0.818824`，低于第三十轮。
- `--infer_checkpoint_ensemble 2`：属于多 checkpoint 组合预测，最终轮规则禁止，不提交。
- `--use_user_sparse_dense_pair_residual`：public AUC 为 `0.819745`，低于第三十轮。

## 训练与推理入口

训练入口：

```bash
bash run.sh
```

推理入口：

```bash
python3 infer.py
```

序列截断 CDF 分析入口：

```bash
python3 seq_truncation_ablation_cdf.py --max_batches 50
```

第十八轮分析提交时，`run.sh` 在训练完成后自动执行该命令，并从 `TRAIN_CKPT_PATH` 查找最新 `*.best_model`。当前最高分配置不再自动运行分析脚本，也不启用第十九轮失败的 `seq_c=256`。推理脚本会从 checkpoint 目录中的 `train_config.json` 恢复模型结构参数，保证训练和评测阶段的模型结构一致。已实现的结构开关同步到：

- `dataset.py`
- `train.py`
- `model.py`
- `infer.py`
- `trainer.py`
- `run.sh`
- `seq_truncation_ablation_cdf.py`

## 总结

当前已验证提分主要来自三个明确的信息补充：

1. 全局时间特征补上当前样本所在时间窗口的信息。
2. 温和 focal loss 改善类别不均衡和难样本学习。
3. dense 分组 projector 补上 user dense 内部语义分组，减少不同尺度特征混合建模造成的信息损失。

第十六轮进一步尝试显式缺失值指示，但 public AUC 降到 `0.822428`，因此不作为最终方案。第十七轮继续尝试 dense 统计值 log1p 压缩，public AUC 为 `0.829444`，略低于第十五轮。第十八轮训练后自动分析提交给出了 `seq_c=256` 的下一步推荐，同时 public AUC 达到 `0.830596`，成为阶段最高已验证提交。第十九轮只测试该 CDF 推荐的序列截断长度，但 public AUC 降到 `0.826961`，因此恢复第十八轮 best。第二十轮只测试 `global_time_scale=0.5`，public AUC 降到 `0.826417`，说明降低全局时间特征强度没有带来收益。第二十一轮只测试 dense AdamW 的 warmup + cosine 调度，public AUC 降到 `0.826405`，因此不采用。第二十二轮只测试 `focal_alpha=0.20`，public AUC 降到 `0.827277`，因此不采用。第二十三轮只测试删除高缺失 scalar int 特征，public AUC 降到 `0.825135`，因此不采用。第二十四轮重跑第十八轮 best 得到 `0.829233`，低于最高记录，因此不覆盖第十八轮。第二十五轮只补 raw `item_id`，训练 AUC 升到 `0.86905`，但 public AUC 降到 `0.825602`，因此不采用。第二十六轮只测试 DIN-lite target-aware pooling，public AUC 降到 `0.824098`，因此恢复第十八轮 best。第二十七轮只测试 skipped sequence hash embedding，public AUC 降到 `0.822743`，因此恢复第十八轮 best。第二十八轮只测试 user dense wide logit，public AUC 降到 `0.826948`，因此恢复第十八轮 best。第二十九轮只测试 `--seed 2024`，public AUC 降到 `0.815106`，因此恢复第十八轮 best。第三十轮改测 step-level validation，只在第十八轮 best 上新增 `--eval_every_n_steps 2000`，public AUC 达到 `0.830964`，成为当前最高已验证提交。第三十一轮只把 `--eval_every_n_steps` 从 `2000` 调到 `1000`，public AUC 为 `0.830387`，低于第三十轮，因此恢复第三十轮 best。第三十二轮切到 `GroupNSTokenizer + ns_groups.json + num_queries=1`，public AUC 降到 `0.818765`，因此恢复第三十轮 best。第三十三轮只新增 `--use_target_query_pool`，public AUC 降到 `0.818824`，因此恢复第三十轮 best。第三十四轮 2-checkpoint 推理平均因规则禁止不提交。第三十五轮只新增 `--use_user_sparse_dense_pair_residual`，public AUC 降到 `0.819745`，因此不采用，当前配置恢复第三十轮 best。
