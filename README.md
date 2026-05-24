# Tencent UNI-REC Challenge 技术报告

本仓库是我在 Tencent UNI-REC Challenge / 腾讯广告算法大赛中的实验代码与技术报告。任务目标是在匿名化广告推荐日志上，利用用户行为序列、用户侧特征、物品侧特征和时间信息预测目标行为，并在官方平台上以 public AUC 作为主要评估指标。

最终采用的是单模型、单 checkpoint、单推理流程。没有使用多模型融合、checkpoint 平均、投票或 stacking。

## 最终结果

当前最高已验证提交是第 30 轮：

| 指标 | 数值 |
| --- | ---: |
| 训练后 AUC | `0.867879` |
| 推理后 public AUC | `0.830964` |
| 推理时间 | `403.25s` |

第 30 轮官方平台分数截图：

![第 30 轮最高分截图](docs/assets/round30-score.png)

相对第一轮 best baseline `0.812437`，public AUC 提升 `+0.018527`。

实验取舍以官方 public AUC 为准。训练后 AUC 和本地 validation AUC 只作为辅助参考；多轮实验表明，本地分数升高并不一定能迁移到 public leaderboard。

## 最终训练配置

最终 `run.sh` 使用第 30 轮配置：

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

这个配置由以下有效改动组成：

1. `rankmixer` non-sequence tokenizer，`user_ns_tokens=5`、`item_ns_tokens=2`、`num_queries=2`。
2. `--use_global_time_features`：加入当前样本全局时间周期特征。
3. `--loss_type focal --focal_alpha 0.25 --focal_gamma 0.25`：使用温和 focal loss。
4. `--use_dense_group_projector`：按语义分组建模 user dense 特征。
5. `--eval_every_n_steps 2000`：训练中进行 step-level validation，用更细粒度 checkpoint selection 选择最终 checkpoint。

## 运行入口

训练：

```bash
bash run.sh
```

推理：

```bash
python3 infer.py
```

序列截断消融分析工具：

```bash
python3 seq_truncation_ablation_cdf.py --max_batches 50
```

`seq_truncation_ablation_cdf.py` 是离线分析工具，不是最终推理流程的一部分。最终提交不依赖该脚本生成预测。

## 代码结构

| 文件 | 作用 |
| --- | --- |
| `run.sh` | 平台训练入口，当前固定为第 30 轮最高分配置 |
| `train.py` | 参数解析、数据集构建、模型构建、训练入口 |
| `trainer.py` | 训练循环、早停、epoch/step validation、checkpoint 保存 |
| `infer.py` | 官方推理入口，从 checkpoint 的 `train_config.json` 恢复模型结构并生成预测 |
| `dataset.py` | Parquet 数据读取、字段 schema、padding/截断、batch 构造 |
| `model.py` | PCVRHyFormer 主体模型、序列编码、RankMixer tokenization、dense group projector |
| `utils.py` | 通用工具函数 |
| `ns_groups.json` | GroupNSTokenizer 的实验分组配置；最终配置不启用 |
| `seq_truncation_ablation_cdf.py` | 第 18 轮新增的序列截断长度分析工具 |

## 最高分模型架构图

```mermaid
flowchart TB
    A["TencentGR Parquet<br/>user_id / item_id / label / timestamp<br/>user_int / user_dense / item_int / seq_a-d"] --> B["PCVRParquetDataset<br/>schema 对齐、padding、序列截断<br/>seq_a/b=256, seq_c/d=512"]

    B --> U0["User Int Sparse<br/>46 fids"]
    U0 --> U1["RankMixerNSTokenizer<br/>user_ns_tokens=5"]

    B --> I0["Item Int Sparse<br/>14 fids"]
    I0 --> I1["RankMixerNSTokenizer<br/>item_ns_tokens=2"]

    B --> D0["User Dense<br/>61, 87, 62-66, 89-91"]
    D0 --> D1["DenseGroupProjector<br/>分组 projector + gate fusion<br/>输出 1 个 user_dense token"]

    B --> S0["Behavior Sequences<br/>seq_a / seq_b / seq_c / seq_d<br/>time buckets"]
    S0 --> S1["Per-domain Transformer Encoders"]
    S1 --> Q0["MultiSeqQueryGenerator<br/>num_queries=2 per domain"]

    B --> T0["Global Timestamp"]
    T0 --> T1["sin/cos day phase<br/>sin/cos week phase"]
    T1 --> T2["Global Time Projection"]

    U1 --> H["MultiSeqHyFormerBlock x2<br/>RankMixer full interaction<br/>d_model=64, heads=4"]
    I1 --> H
    D1 --> H
    Q0 --> H

    H --> R0["Final Representation"]
    T2 --> R0
    R0 --> C0["MLP Classifier"]
    C0 --> O0["Logit -> Sigmoid Prediction"]

    O0 --> L0["Training Loss<br/>Focal Loss alpha=0.25, gamma=0.25"]
    O0 --> E0["Checkpoint Selection<br/>eval_every_n_steps=2000"]
    E0 --> P0["Official infer.py<br/>single model.pt, no ensemble<br/>public AUC 0.830964"]
```

## 模型方案

整体模型是 `PCVRHyFormer`，核心思路是把非序列多字段特征和多域行为序列统一到 token 交互框架中。

主要模块：

1. 用户和 item 稀疏特征通过 `RankMixerNSTokenizer` 转为 non-sequence tokens。
2. `seq_a`、`seq_b`、`seq_c`、`seq_d` 四个行为域分别进行序列编码。
3. `MultiSeqQueryGenerator` 生成 query tokens。
4. `MultiSeqHyFormerBlock` 融合序列 token 与 non-sequence tokens。
5. 最终 MLP 输出二分类 logit。

最终 token 结构保持稳定：

| token 类型 | 数量 |
| --- | ---: |
| user sparse NS tokens | `5` |
| item sparse NS tokens | `2` |
| user dense token | `1` |
| item dense token | `0` |
| sequence query tokens | `num_queries * 4 = 8` |

在 `d_model=64`、`num_queries=2` 下，整体 token 数满足 RankMixer 结构约束。

## 有效提分点

### 1. 全局时间特征

第 6 轮只新增 `--use_global_time_features`。

| 对比 | public AUC |
| --- | ---: |
| 第 1 轮 baseline | `0.812437` |
| 第 6 轮 + 全局时间特征 | `0.818828` |

实现方式：

```text
timestamp -> day phase / week phase -> sin/cos -> projection -> add to final representation
```

具体特征：

```text
sin(day_phase)
cos(day_phase)
sin(week_phase)
cos(week_phase)
```

有效原因：比赛训练集和测试集存在时间位置差异，只使用序列内部 time bucket 不足以表达当前样本的全局时间上下文。全局时间特征补上了当前请求发生在日周期、周周期中的位置。

### 2. Focal Loss

第 8-12 轮围绕 focal loss 做局部实验。最终选择：

```bash
--loss_type focal
--focal_alpha 0.25
--focal_gamma 0.25
```

| 轮次 | 配置 | public AUC | 结论 |
| --- | --- | ---: | --- |
| 8 | `alpha=0.25,gamma=1.0` | `0.821567` | 有效 |
| 9 | `alpha=0.25,gamma=0.5` | `0.823347` | 有效 |
| 10 | `alpha=0.25,gamma=0.25` | `0.825397` | 最优 focal 配置 |
| 11 | `alpha=0.25,gamma=0.1` | `0.819400` | gamma 过低，掉分 |
| 12 | `alpha=0.25,gamma=0.30` | `0.821982` | 低于 `0.25` |
| 14 | `alpha=0.30,gamma=0.25` | `0.824903` | 接近但低于第 10 轮 |

结论：当前数据适合较温和的 focal 强度。`gamma=0.25` 比 `1.0/0.5/0.1/0.30` 都更稳。

### 3. User Dense 分组建模

第 15 轮只新增 `--use_dense_group_projector`。

| 对比 | public AUC |
| --- | ---: |
| 第 10 轮时间特征 + focal | `0.825397` |
| 第 15 轮 + dense group projector | `0.829808` |

原始 dense 处理：

```text
所有 user_dense_feats 拼接 -> Linear -> 1 个 user_dense token
```

观察官方 demo 字段后发现，user dense 内部不是同一种语义：

| 分组 | 字段 | 形态 |
| --- | --- | --- |
| embedding 组 1 | `user_dense_feats_61` | 固定长度 embedding 类向量 |
| embedding 组 2 | `user_dense_feats_87` | 固定长度 embedding 或稀疏化向量 |
| 对齐统计组 | `user_dense_feats_62-66` | 与 `user_int_feats_62-66` 对齐的统计值 |
| 固定分数组 | `user_dense_feats_89-91` | 与 `user_int_feats_89-91` 对齐的分数或 embedding |

改进后：

```text
dense 61    -> projector
dense 87    -> projector
dense 62-66 -> projector
dense 89-91 -> projector
group vectors -> gate fusion -> 仍输出 1 个 user_dense token
```

这个改动不新增 RankMixer token，也不改变 token 数量结构。收益主要来自减少不同尺度、不同语义 dense 特征被同一个 Linear 混合时的信息污染。

### 4. Step-level Validation

第 30 轮只新增：

```bash
--eval_every_n_steps 2000
```

| 对比 | public AUC |
| --- | ---: |
| 第 18 轮 best | `0.830596` |
| 第 30 轮 + step validation 2000 | `0.830964` |
| 第 31 轮 step validation 1000 | `0.830387` |

结论：更细粒度地选择 checkpoint 有收益，但过于频繁的 validation 可能选到本地 valid 噪声。`2000` 比 `1000` 更适合当前训练过程。

## 分析工具与未采用结果

### 序列截断 CDF 分析

第 18 轮加入 `seq_truncation_ablation_cdf.py`，在训练完成后用当前 best checkpoint 对 validation tail 做单 domain 截断长度消融。

默认 baseline：

```text
seq_a:256,seq_b:256,seq_c:512,seq_d:512
```

工具测试：

| domain | 候选长度 |
| --- | --- |
| `seq_a` | `64,128,256,384,512` |
| `seq_b` | `64,128,256,384,512` |
| `seq_c` | `128,256,512,768,1024` |
| `seq_d` | `128,256,512,768,1024` |

第 18 轮分析推荐：

```bash
--seq_max_lens seq_a:256,seq_b:256,seq_c:256,seq_d:512
```

但第 19 轮按推荐提交后 public AUC 降到 `0.826961`。因此这个工具只作为理解模型和数据的分析工具，不作为最终配置依据。

### 禁止使用的 checkpoint ensemble

第 34 轮曾尝试 2-checkpoint 推理平均，但最终轮规则禁止多 checkpoint 或多模型预测结果组合，因此没有作为合法最终方案提交，也不作为开源最终方案的一部分。

## 完整实验记录

| 轮次 | 改动 | 训练后 AUC | public AUC | 推理时间(s) | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | RankMixer baseline：`user_ns=5,item_ns=2,num_queries=2` | `0.862` | `0.812437` | `226.32` | 初始 best |
| 2 | `valid_ratio=0.05` | `0.860` | `0.807000` | `371.07` | 掉分 |
| 3 | `user_ns_tokens=4,item_ns_tokens=3` | `0.860` | `0.809839` | `400.40` | 掉分 |
| 4 | `lr=0.0002` | `0.862` | `0.811631` | `385.99` | 接近但低于 baseline |
| 5 | `reinit_cardinality_threshold=100000` | `0.857` | `0.797715` | `403.27` | 明显掉分 |
| 6 | 全局时间特征 | `0.864660` | `0.818828` | `218.11` | 有效 |
| 7 | 全局 day bucket | `0.863600` | `0.808137` | `316.71` | 掉分 |
| 8 | focal `alpha=0.25,gamma=1.0` | `0.863946` | `0.821567` | `307.12` | 有效 |
| 9 | focal `gamma=0.5` | `0.864370` | `0.823347` | `290.36` | 有效 |
| 10 | focal `gamma=0.25` | `0.864323` | `0.825397` | `316.59` | 有效 |
| 11 | focal `gamma=0.1` | `0.864143` | `0.819400` | `326.67` | 掉分 |
| 12 | focal `gamma=0.30` | `0.863710` | `0.821982` | `282.96` | 掉分 |
| 13 | 全局序列长度特征 | `0.863810` | `0.817616` | `394.15` | 掉分 |
| 14 | focal `alpha=0.30` | `0.864850` | `0.824903` | `404.22` | 接近但低于第 10 轮 |
| 15 | dense group projector | `0.868160` | `0.829808` | `337.95` | 有效 |
| 16 | missing indicators | `0.866466` | `0.822428` | `186.53` | 掉分 |
| 17 | dense stat `log1p` | `0.868440` | `0.829444` | `267.49` | 接近但低于第 15 轮 |
| 18 | 训练后自动跑序列截断 CDF 分析 | `0.867880` | `0.830596` | `205.40` | 曾是 best |
| 19 | CDF 推荐 `seq_c=256` | `0.867770` | `0.826961` | `263.25` | 掉分 |
| 20 | `global_time_scale=0.5` | `0.867990` | `0.826417` | `345.77` | 掉分 |
| 21 | dense AdamW warmup + cosine | `0.868498` | `0.826405` | `370.63` | 掉分 |
| 22 | `focal_alpha=0.20` | `0.868014` | `0.827277` | `349.26` | 掉分 |
| 23 | 删除高缺失 scalar int 特征 | `0.866840` | `0.825135` | `309.91` | 掉分 |
| 24 | 重跑第 18 轮 best | `0.868178` | `0.829233` | `164.64` | 低于最高记录 |
| 25 | hashed raw `item_id` | `0.869050` | `0.825602` | `346.04` | 训练升高但 public 掉分 |
| 26 | DIN-lite target-aware pooling | `0.868024` | `0.824098` | `148.85` | 掉分 |
| 27 | skipped sequence hash embedding | `0.867848` | `0.822743` | `402.15` | 掉分 |
| 28 | user dense wide logit | `0.867358` | `0.826948` | `299.26` | 掉分 |
| 29 | seed 2024 | `0.866764` | `0.815106` | `297.51` | 明显掉分 |
| 30 | `eval_every_n_steps=2000` | `0.867879` | `0.830964` | `403.25` | 当前 best |
| 31 | `eval_every_n_steps=1000` | `0.867861` | `0.830387` | `321.18` | 低于第 30 轮 |
| 32 | GroupNSTokenizer + `ns_groups.json` | `0.867248` | `0.818765` | `271.86` | 掉分 |
| 33 | target-aware query pooling | `0.867378` | `0.818824` | `259.07` | 掉分 |
| 34 | 2-checkpoint inference ensemble | 未提交 | 未提交 | 未提交 | 规则禁止，不采用 |
| 35 | user sparse-dense pair residual | `0.861740` | `0.819745` | `323.90` | 掉分 |

## 为什么很多实验会过拟合

后期实验中，多数新增信息或新增结构都提升不了 public AUC，典型现象是训练 AUC 接近或升高，但 public 明显下降。例如：

- 第 21 轮 dense scheduler：训练 AUC `0.868498`，public `0.826405`。
- 第 25 轮 raw item id hash：训练 AUC `0.869050`，public `0.825602`。
- 第 26-28 轮 DIN/hash/wide 分支均出现 public 掉分。

这说明本任务后期主要瓶颈不是训练集表达能力，而是 local-public gap。高基数 ID、额外序列 hash、更复杂 target-aware pooling 和辅助 logit 分支都容易让模型记住训练分布中的局部模式，未必能泛化到 public test。

因此最终保留的是低扰动、稳定、能在 public 上直接验证有效的改动：

- 全局时间特征。
- 温和 focal loss。
- user dense 语义分组。
- step-level checkpoint selection。

## 分支说明

| 分支 | 说明 |
| --- | --- |
| `main` | 开源和最终报告分支。README 面向复现和技术报告，`run.sh` 保持第 30 轮最高已验证配置。 |
| `experiment/best-training` | [lizuju](https://github.com/lizuju) 的测试分支，保留更多后期实验代码、失败方向记录和回滚过程。适合查看完整实验轨迹。 |
| `original` | 历史保留分支，用于保留早期项目说明或对照快照。 |
| `origin/dev` | [zhudachang234](https://github.com/zhudachang234) 的测试分支，包含更激进或未进入最终方案的尝试，不作为最终复现入口。 |

如果只想复现最终方案，请使用 `main` 的 `run.sh`。如果想看每轮为什么改、为什么回滚，可以看 `experiment/best-training` 和 `docs/第一轮以来提交实验记录.md`。

## docs 目录说明

| 文档 | 内容 |
| --- | --- |
| `docs/第一轮以来提交实验记录.md` | 最重要的实验流水账。记录每轮参数、分数、推理时间、结论和回滚原因。 |
| `docs/demo_1000字段分析.md` | 官方 demo parquet 的字段分析，用于理解 user dense 分组、缺失模式和 int/dense 对齐关系。 |
| `docs/参数测试.md` | 参数测试记录和局部实验笔记。 |
| `docs/模型架构改造学习路线.md` | 对后续模型结构改造方向的学习路线和想法整理。 |
| `docs/官方案例学习指南.md` | 官方 baseline 和案例代码的学习说明。 |
| `docs/代码精读-01-train.md` | `train.py` 阅读笔记。 |
| `docs/代码精读-02-trainer.md` | `trainer.py` 阅读笔记。 |
| `docs/代码精读-02-model.md` | `model.py` 阅读笔记。 |
| `docs/HyFormer论文与官方代码对照.md` | HyFormer 论文结构和本项目代码实现之间的对照。 |
| `docs/*.pdf` | HyFormer、OneTrans、InterFormer、HSTU 等相关论文和翻译资料，主要用于方案调研。 |

## 复现注意事项

1. 官方完整训练数据不在仓库中，需要在比赛平台通过 `TRAIN_DATA_PATH` 读取。
2. Hugging Face demo 数据只用于字段结构分析，不代表完整训练集分布。
3. 推理阶段依赖 checkpoint 目录中的 `train_config.json` 和 `schema.json` 恢复模型结构。
4. 最终方案是单模型、单 checkpoint 推理，不使用任何 ensemble。
5. 如果在本地没有完整数据和 GPU 环境，只能做语法检查和轻量脚本检查，不能复现官方分数。

## 验证命令

提交前使用过的轻量检查：

```bash
bash -n run.sh
PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile dataset.py train.py infer.py trainer.py model.py seq_truncation_ablation_cdf.py
git diff --check
```

这些检查只能确认脚本语法和 Python 编译通过，最终 AUC 仍以官方平台训练和推理结果为准。
