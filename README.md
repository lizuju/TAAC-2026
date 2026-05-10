# 腾讯广告算法大赛 UNI-REC 赛道技术报告

## 方案概览

本项目面向 Tencent UNI-REC Challenge 的广告推荐排序任务，目标是在匿名化用户行为序列、用户特征和 item 特征上预测目标转化行为。当前方案以 `PCVRHyFormer` 为主体模型，统一建模多域行为序列和非序列多字段特征，并通过逐轮单变量实验优化 public AUC。

最高已验证提交为第十五轮：

| 指标 | 数值 |
| --- | ---: |
| 训练后 AUC | `0.868160` |
| 推理后 public AUC | `0.829808` |
| 推理时间 | `337.95s` |

相对第一轮 best baseline `0.812437`，public AUC 提升 `+0.017371`。相对第十轮 best `0.825397`，第十五轮继续提升 `+0.004411`。

第十六轮当前待测方向是在第十五轮基础上只增加 `--use_missing_indicators`，用于显式建模缺失值模式。该轮结果尚未产出，因此本文将第十五轮作为最高已验证分数，将第十六轮作为当前技术方案迭代。

## 当前待测配置

当前 active 配置位于 `run.sh`：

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
    --use_missing_indicators \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 0.25 \
    --num_workers 8 \
    "$@"
```

该配置在第十五轮 best 上只新增 `--use_missing_indicators`，不叠加已验证掉分的 `valid_ratio=0.05`、`user_ns_tokens=4/item_ns_tokens=3`、`lr=0.0002`、`reinit_cardinality_threshold=100000`、`use_global_day_bucket`、`use_global_seq_len_features` 等参数，也不改 focal、batch size、NS token 配比或 dense 分组结构。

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

第十五轮加入 `--use_dense_group_projector` 后，public AUC 从第十轮 `0.825397` 提升到 `0.829808`，是当前最高分。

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

### 4. 缺失值指示特征

第十六轮当前待测方向是 `--use_missing_indicators`。这个改动来自官方 demo 的字段观察：多个 user/item int 字段和 user dense 字段缺失率较高，但原始 dataset 会把 `null`、`-1`、空列表和 padding 都压成 `0`，模型无法区分“字段真的缺失”和“字段存在但为空或未知”。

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

这个设计继续保持 RankMixer token 数不变，不改变 `d_model % T` 约束。它的目标是补充冷启动、字段覆盖不足、匿名特征缺省等模式信息。第十六轮仍属于单变量实验，结果出来前不把它视为已验证提分点。

## 主要实验记录

| 轮次 | 改动 | 训练后 AUC | public AUC | 推理时间(s) | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | RankMixer baseline：`user_ns=5,item_ns=2,num_queries=2` | `0.862` | `0.812437` | `226.32` | 初始 best |
| 6 | 增加全局时间特征 | `0.86466` | `0.818828` | `218.11` | 有效 |
| 8 | 增加 focal loss，`alpha=0.25,gamma=1.0` | `0.863946` | `0.821567` | `307.12` | 有效 |
| 9 | `gamma=0.5` | `0.86437` | `0.823347` | `290.36` | 有效 |
| 10 | `gamma=0.25` | `0.864323` | `0.825397` | `316.59` | 曾是 best |
| 14 | `alpha=0.30,gamma=0.25` | `0.86485` | `0.824903` | `404.22` | 接近但低于第十轮 |
| 15 | 增加 dense 分组 projector | `0.868160` | `0.829808` | `337.95` | 当前 best |
| 16 | 增加缺失值指示特征 | 待测试 | 待测试 | 待测试 | 当前待测 |

已验证但不采用的方向：

- `--valid_ratio 0.05`：public AUC 降到 `0.807`。
- `--user_ns_tokens 4 --item_ns_tokens 3`：public AUC 为 `0.809839`。
- `--lr 0.0002`：public AUC 为 `0.811631`。
- `--reinit_cardinality_threshold 100000`：public AUC 为 `0.797715`。
- `--use_global_day_bucket`：public AUC 为 `0.808137`。
- `--use_global_seq_len_features`：public AUC 为 `0.817616`，且推理变慢。

## 训练与推理入口

训练入口：

```bash
bash run.sh
```

推理入口：

```bash
python3 infer.py
```

推理脚本会从 checkpoint 目录中的 `train_config.json` 恢复模型结构参数，保证训练和评测阶段的模型结构一致。新增结构开关已同步到：

- `dataset.py`
- `train.py`
- `model.py`
- `infer.py`
- `trainer.py`
- `run.sh`

## 总结

当前已验证提分主要来自三个明确的信息补充：

1. 全局时间特征补上当前样本所在时间窗口的信息。
2. 温和 focal loss 改善类别不均衡和难样本学习。
3. dense 分组 projector 补上 user dense 内部语义分组，减少不同尺度特征混合建模造成的信息损失。

第十六轮进一步尝试显式缺失值指示，目标是在不新增 token 的前提下补充字段缺失模式。当前最高已验证提交仍为第十五轮，public AUC `0.829808`，推理时间 `337.95s`。
