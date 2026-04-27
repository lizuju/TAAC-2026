# KDD Cup 2026 Tencent UNI-REC Challenge 项目说明

本文档记录当前项目的比赛背景、数据字段、训练平台资源和代码运行前置条件，方便后续继续改进模型、训练脚本和推理提交入口。

## 比赛基本信息

- 比赛名称：Towards Unifying Sequence Modeling and Feature Interaction for Large-scale Recommendation (Tencent UNI-REC Challenge)
- 所属赛事：KDD Cup 2026 Tencent UNI-REC Challenge
- 官方入口：https://algo.qq.com/leaderboard
- Demo 数据页：https://huggingface.co/datasets/TAAC2026/data_sample_1000
- 重要说明：Hugging Face 页面只是 demo/sample 数据，不是真实比赛训练集。真实数据集不公开，需要在比赛平台运行代码读取。Demo 与真实数据的 120 列字段布局一致，因此代码应依赖字段 schema，而不是依赖 demo 的数据规模或统计分布。

## 任务目标

本比赛面向大规模推荐/广告排序场景，核心目标是在工业级匿名广告日志上预测用户与广告/物品交互后的目标行为。

比赛主题强调统一建模两类信息：

- 用户行为序列：用户与 item 的历史交互事件，例如曝光、点击、转化等，并包含时间戳、行为类型和其他 side information。
- 非序列多字段特征：用户属性、item 属性、上下文信号和交叉特征等。

参赛方案鼓励构建单一、同质化、可堆叠的统一 backbone/block，同时处理序列建模和多字段特征交互，而不是把序列模型和特征交互模型完全割裂。

## 数据集说明

比赛数据来自真实广告日志，但经过完全匿名化处理，不反映腾讯广告平台的精确线上生产特征。

隐私与匿名化约束：

- 稀疏特征全部表示为匿名整数 ID。
- 稠密特征提供为固定长度或对齐的 float 向量。
- 不提供原始文本、图片、URL 或任何个人身份信息。

数据规模：

- 初赛数据包含约 2 亿条用户序列。
- 数据采用 flat column layout，所有特征都是顶层列，不使用嵌套 struct/array 结构作为顶层分组。

## 字段总览

数据共 120 列，分为 5 个大类：

| 类别 | 数量 | 数据类型 | 说明 |
| --- | ---: | --- | --- |
| ID & Label | 5 | int64 / int32 | 核心 ID、标签和时间戳 |
| User Int Features | 46 | int64 / list<int64> | 离散用户特征，包括单值特征和多值数组特征 |
| User Dense Features | 10 | list<float> | 连续用户特征，包括 embedding 和与部分 int 特征逐元素对齐的统计信号 |
| Item Int Features | 14 | int64 / list<int64> | 离散 item 特征，包括 item 类别、类型和多标签信息 |
| Domain Sequence Features | 45 | list<int64> | 来自 4 个行为域的序列特征 |

## ID & Label 字段

这 5 列没有 null 值。

| 字段 | 类型 |
| --- | --- |
| user_id | int64 |
| item_id | int64 |
| label_type | int32 |
| label_time | int64 |
| timestamp | int64 |

当前代码中训练标签按 `label_type == 2` 映射为正样本，其余为负样本。

## User Int Features

共 46 列。

Scalar int64，共 35 列：

- `user_int_feats_{1, 3, 4, 48-59, 82, 86, 92-109}`

Array `list<int64>`，共 11 列：

- `user_int_feats_{15, 60, 62-66, 80, 89-91}`

这些特征描述用户基础属性、偏好和多值类别信号。

## User Dense Features

共 10 列，均为 `list<float>`。

用户 embedding 类特征，共 2 列：

- `user_dense_feats_{61, 87}`

与对应 user int array 特征逐元素对齐的稠密统计特征，共 8 列：

- `user_dense_feats_{62-66, 89-91}`

对齐关系：

- `user_int_feats_62` 对应 `user_dense_feats_62`
- `user_int_feats_63` 对应 `user_dense_feats_63`
- `user_int_feats_64` 对应 `user_dense_feats_64`
- `user_int_feats_65` 对应 `user_dense_feats_65`
- `user_int_feats_66` 对应 `user_dense_feats_66`
- `user_int_feats_89` 对应 `user_dense_feats_89`
- `user_int_feats_90` 对应 `user_dense_feats_90`
- `user_int_feats_91` 对应 `user_dense_feats_91`

示例：

```text
user_int_feats_62:   [1, 2, 3]
user_dense_feats_62: [10.5, 20, 15.5]
```

含义：两个数组按位置逐元素对齐。第 1 个 int 值 `1` 表示某个匿名实体或类别，第 1 个 dense 值 `10.5` 是该实体对应的统计量、分数、概率或停留时长等信号。

## Item Int Features

共 14 列。

Scalar int64，共 13 列：

- `item_int_feats_{5-10, 12-13, 16, 81, 83-85}`

Array `list<int64>`，共 1 列：

- `item_int_feats_{11}`

这些特征描述 item 类别、类型和多标签信息。

## Domain Sequence Features

共 45 列，全部为 `list<int64>`，来自 4 个行为域。

Domain A，共 9 列：

- `domain_a_seq_{38-46}`

Domain B，共 14 列：

- `domain_b_seq_{67-79, 88}`

Domain C，共 12 列：

- `domain_c_seq_{27-37, 47}`

Domain D，共 10 列：

- `domain_d_seq_{17-26}`

当前项目代码中序列域命名通常映射为：

- `seq_a` 对应 `domain_a_seq_*`
- `seq_b` 对应 `domain_b_seq_*`
- `seq_c` 对应 `domain_c_seq_*`
- `seq_d` 对应 `domain_d_seq_*`

序列特征中部分列会作为 timestamp 列，用于构造时间差 bucket。具体 timestamp fid 由比赛平台提供的 `schema.json` 决定。

## 评估规则

主榜指标：

- ROC-AUC，越高越好。

Leaderboard 规则：

- Public leaderboard 使用指定 public test set。
- 最终排名使用单独 held-out private test set。
- 获奖排名由客观可测指标决定，即 ROC-AUC 和推理延迟约束，不包含随机抽选或概率因素。

推理延迟约束：

- 每个提交必须满足官方评测环境中的 track/round-specific inference latency limit。
- 超过延迟预算的提交会被判为无效，不参与排名，即使 ROC-AUC 较高也无效。
- 官方会定义具体延迟测量方式，包括硬件、batch size、warm-up 策略、均值或分位数统计方式等。

Tie-breaking：

1. 若 ROC-AUC 完全相同，优先选择官方测量下推理延迟更低的提交。
2. 若仍相同，再按更早提交时间或官方平台公布的其他确定性规则处理。
3. 不使用随机方式打破平局。

## 创新奖

除 leaderboard 排名外，比赛还设置两个创新奖：

- Unified Block Innovation Award，奖金 45,000 美元。
- Scaling Law Innovation Award，奖金 45,000 美元。

创新奖独立于 leaderboard 排名。最终由委员会综合技术报告、代码、方法新颖性和洞察决定，尤其关注：

- 是否提出统一序列建模和多字段特征交互的 block/backbone。
- 是否围绕推荐模型 scaling law 提供有价值实验或分析。

## 关键日期

- 官方网站上线：2026-03-05 23:59:59 AOE
- Demo 数据发布：2026-03-15 23:59:59 AOE
- 全球报名：2026-03-19 至 2026-04-23 23:59:59 AOE
- Round 1：2026-04-24 至 2026-05-23 23:59:59 AOE

## 训练平台资源

当前比赛训练平台已知资源：

| 资源 | 配置 |
| --- | --- |
| GPU | NVIDIA H20 |
| GPU 显存 | 19574 MiB，约 20GB |
| CPU | AMD EPYC 9K84 96-Core Processor，双路 |
| 逻辑 CPU | 384 |
| 系统内存 | 2.2 TiB |
| `/dev/shm` | 12G |
| 根盘/容器盘 | 12T |
| 大文件共享盘 | `/apdcephfs_fsgm2/share_305170765` |
| 共享盘容量 | 977T |

工程影响：

- GPU 显存约 20GB，模型规模、embedding 表、batch size 和序列长度必须受控。
- CPU 和系统内存非常充足，可以较积极地做 Parquet 读取、预处理和 DataLoader worker 并行。
- `/dev/shm` 只有 12G，不能无限提高 DataLoader worker 和 prefetch；当前 `dataset.py` 已设置 `torch.multiprocessing.set_sharing_strategy('file_system')`，用于绕开共享内存不足问题。
- 数据与 checkpoint 应优先放在平台指定的大共享盘或官方环境变量路径下，不能假设本地 Windows 路径存在。

## 当前项目结构

当前目录核心文件：

- `dataset.py`：Parquet IterableDataset，读取原始 flat columns，根据 `schema.json` 构造 user/item/sequence tensors，并构造 time bucket。
- `model.py`：`PCVRHyFormer` 模型，包含非序列 NS tokenization、序列 embedding、HyFormer blocks、RankMixer 风格 token mixing、RoPE/Transformer/LongerEncoder 等组件。
- `train.py`：训练入口，解析参数和环境变量，构造 dataset、model、trainer。
- `trainer.py`：训练循环，支持 BCE/Focal loss，验证 ROC-AUC，early stopping，checkpoint sidecar 保存。
- `utils.py`：日志、随机种子、early stopping、focal loss。
- `run.sh`：平台训练启动脚本示例。
- `ns_groups.json`：非序列特征分组示例，不是强制方案。

## 当前模型设计摘要

当前模型是 `PCVRHyFormer` 风格实现，主要流程：

1. 将 user int / item int 特征 token 化为 non-sequential tokens，即 NS tokens。
2. 将 user dense 特征整体投影成 dense NS token。
3. 对 4 个序列域分别做 side-info embedding 和序列编码。
4. 基于 NS tokens 和每个序列域 pooled 表示生成 query tokens。
5. 使用多层 `MultiSeqHyFormerBlock` 融合：
   - query tokens
   - NS tokens
   - sequence tokens
6. 拼接所有序列域 query tokens，投影后进入二分类 classifier。

当前可选组件：

- NS tokenizer：
  - `rankmixer`
  - `group`
- sequence encoder：
  - `swiglu`
  - `transformer`
  - `longer`
- rank mixer mode：
  - `full`
  - `ffn_only`
  - `none`
- loss：
  - `bce`
  - `focal`

## 运行前置条件

训练入口依赖以下路径参数或环境变量：

| 变量/参数 | 说明 |
| --- | --- |
| `TRAIN_DATA_PATH` / `--data_dir` | 训练数据目录，包含 `*.parquet` 和默认 `schema.json` |
| `--schema_path` | schema 路径；不指定时默认 `<data_dir>/schema.json` |
| `TRAIN_CKPT_PATH` / `--ckpt_dir` | checkpoint 输出目录 |
| `TRAIN_LOG_PATH` / `--log_dir` | 日志目录 |
| `TRAIN_TF_EVENTS_PATH` | TensorBoard events 输出目录 |

注意：

- 当前 `train.py` 会直接创建 `ckpt_dir`、`log_dir`、`tf_events_dir`，这些值不能为空。
- 比赛平台真实数据路径需要以官方环境变量或平台挂载目录为准。
- 本地 demo 数据只用于代码冒烟测试，不能代表真实训练效果。

## 当前默认启动配置

`run.sh` 当前 active 配置：

```bash
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"
```

含义：

- 使用 RankMixer 风格 NS tokenizer，不依赖 `ns_groups.json`。
- user NS token 数为 5。
- item NS token 数为 2。
- 每个序列域生成 2 个 query tokens。
- 跳过 vocab size 超过 1,000,000 的 embedding 表，降低显存压力。
- DataLoader worker 数为 8。

## 推理入口

当前已补充 `infer.py`，用于从训练产出的 checkpoint 目录加载模型并生成预测文件。

推理脚本默认读取 checkpoint 目录中的 sidecar 文件：

- `model.pt`：模型参数。
- `schema.json`：字段 schema。
- `train_config.json`：训练时超参，用于重建完全一致的模型结构。
- `ns_groups.json`：如果训练时使用了分组 tokenizer，则从 checkpoint 目录或配置路径读取；否则使用 singleton groups。

示例：

```bash
python3 -u infer.py \
    --ckpt_path /path/to/global_step7248.layer=2.head=4.hidden=64.best_model \
    --data_dir /data_ams/academic_training_data \
    --output_path predictions.csv \
    --batch_size 256 \
    --num_workers 0
```

比赛平台如果不允许自定义参数，也可以直接运行：

```bash
python3 -u infer.py
```

此时脚本会自动读取常见平台环境变量：

- 官方评测数据目录：`EVAL_DATA_PATH`
- 官方模型目录：`MODEL_OUTPUT_PATH`
- 官方结果目录：`EVAL_RESULT_PATH`

同时兼容以下备用变量：

- 数据目录：`TEST_DATA_PATH`、`PREDICT_DATA_PATH`、`INFER_DATA_PATH`、`TRAIN_DATA_PATH`
- checkpoint：`PREDICT_MODEL_PATH`、`MODEL_PATH`、`CKPT_PATH`、`TRAIN_CKPT_PATH`
- 输出路径：`PREDICT_OUTPUT_PATH`、`OUTPUT_PATH`、`RESULT_PATH`、`SUBMISSION_PATH`
- 日志目录：`PREDICT_LOG_PATH`、`EVAL_LOG_PATH`、`INFER_LOG_PATH`、`TRAIN_LOG_PATH`

如果 checkpoint 变量指向的是根目录而不是具体模型目录，`infer.py` 会优先自动选择最新的 `*.best_model/model.pt`。

官方默认输出：

```text
<EVAL_RESULT_PATH>/predictions.json
```

JSON 格式：

```json
{
  "predictions": {
    "user_id": 0.123
  }
}
```

如果手工传 `--output_path predictions.csv` 或 `--output_path predictions.parquet`，则输出字段为：

- `user_id`
- `item_id`
- `prediction`

注意：

- `--num_workers 0` 能最大程度保持输出顺序和输入文件顺序一致；如果官方只按 `user_id/item_id` 对齐，可以提高 worker 数来加速。
- `--warmup_batches` 只影响延迟统计，不会跳过任何预测输出。
- `--amp_dtype bf16` 或 `--amp_dtype fp16` 可用于测速，但可能造成轻微数值差异，正式提交前需要验证 AUC 和延迟。
- 官方自带 infer 脚本使用 `predictions.json` 格式，因此零参数模式默认使用该格式。

## 后续优化原则

后续改代码时应同时考虑：

- AUC：主榜排名指标。
- 推理延迟：硬性有效性门槛。
- 20GB H20 显存：训练和推理都必须控制显存。
- 真实平台数据规模：不能依赖 demo 数据规模，必须按 2 亿级样本和大规模 Parquet IO 设计。
- `/dev/shm=12G`：DataLoader 不能过度依赖共享内存。
- schema 驱动：字段顺序、维度、vocab size、timestamp fid 应来自 `schema.json`。
- 提交闭环：后续需要检查或补齐官方要求的推理入口，例如 `infer.py`、模型加载、预测输出格式和延迟测试脚本。

## 已知注意点

- `model.py` 和 `dataset.py` 中存在部分乱码注释，功能不一定受影响，但后续建议清理，便于维护。
- 当前仓库已补充通用 `infer.py`，但官方最终提交格式和评测入口仍需以比赛平台文档为准。
- 训练标签当前假设为 `label_type == 2`，若官方任务定义或提交阶段要求不同，需要以官方文档和平台 runtime 为准。
- `schema.json` 是关键文件。模型构造、字段维度、vocab size、序列域 timestamp fid 都依赖它。
