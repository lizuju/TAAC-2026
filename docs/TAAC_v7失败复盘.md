# TAAC v7 结构实验失败复盘

本文记录 `--use_taac_v7` 这条结构改造线的实验现象、失败原因判断，以及后续应避免重复投入的点。

## 1. 实验结论

当前实现的 TAAC v7 / SPHINX+ 方向暂时放弃。

主要原因不是某一个小模块有问题，而是整条 v7 信息路径让模型更容易记忆训练集，继续训练后验证集泛化明显下降。即使做了多组消融和正则限制，仍然无法稳定超过原始 baseline。

当前目标是提升 public AUC。既然原 baseline 已经能到约 `0.862`，而 v7 多次实验无法稳定超过它，就不应继续把主要时间押在 v7 主干上。

## 2. 观察到的现象

典型现象：

- 第 1 轮 AUC 可以较高，例如约 `0.852`。
- 第 2 轮开始 AUC 下降，例如从 `0.852` 降到 `0.83`。
- 更激进配置下，第 3 轮之后验证 AUC / LogLoss 会明显恶化。
- 训练 loss 持续下降，但验证集指标变差，说明模型在训练集上继续拟合，却没有学到更泛化的规律。

这不是普通的“训练还不够”，而是明显的泛化问题。

## 3. 已尝试过的修正

已经尝试过或实现过的修正包括：

- 降低 `lr`，例如从 `0.0002` 降到 `0.00005` / `0.00008`。
- 降低 `sparse_lr`，例如从 `0.05` 降到 `0.01` / `0.02`。
- 增大 `dropout_rate`。
- 限制 v7 cross attention 读取序列长度：`taac_cross_recent_k=128/256`。
- 降低 semantic hash bucket：`semantic_hash_bucket_size=50000/100000`。
- 增加 semantic role dropout：`semantic_role_dropout=0.10/0.20`。
- 给 v7 residual 分支增加 zero-init / small-init scale。
- 尝试关闭 `LowRankCrossNet`：`--no_lowrank_cross_head`。
- 尝试关闭 `DomainGate`：`--no_domain_gate`。
- 尝试关闭 `SemanticSeqEmbedder`：`--no_semantic_seq`。

这些修正确实能缓解一部分训练曲线崩坏，但没有从根本上让 v7 稳定超过 baseline。

## 4. 失败原因判断

### 4.1 v7 主干改变了信息路径，容易放大高基数 ID 记忆

推荐系统数据里有大量高基数离散 ID，例如 item、user、domain sequence 中的 item/action/other ID。

这些 ID 很容易让模型记住训练样本中的局部共现关系。v7 增加了更直接的 NS-token 和 sequence-token 交互路径，信息变多了，但也更容易把训练集细节记进去。

### 4.2 NS 直接读长序列风险较高

v7 的 HomogeneousHybridBlock 让 NS tokens 对序列 token 做 cross attention。

这个设计理论上能增强非序列特征和历史行为的交互，但在当前数据上，长序列中有大量稀疏 ID。NS 直接读取这些 token，会让模型更容易基于历史 ID 做记忆，而不是学习稳定模式。

虽然已经加入 `taac_cross_recent_k` 限制最近 K 个 token，但当前实现仍然没有完全复刻图里提到的 Pyramid Compression，所以长序列压缩和去噪能力不足。

### 4.3 新增模块数量多，消融后仍有多条强路径

v7 同时引入了：

- DenseGroupProjector
- SemanticSeqEmbedder
- HomogeneousHybridBlock
- DomainGate
- TokenSE
- LowRankCrossNet / AdvancedPredictionHead

单独关闭 `DomainGate` 或 `LowRankCrossNet` 并不能完全解决过拟合，因为核心问题并不只在输出头或 domain 权重，而在整条 backbone 的交互方式。

### 4.4 `--no_semantic_seq` 仍然过拟合，说明 semantic seq 不是唯一主因

关闭 `SemanticSeqEmbedder` 后，v7 仍然保留：

- DenseGroupProjector
- HomogeneousHybridBlock
- TokenSE
- v7 的 NS/sequence 交互路径

因此 `--no_semantic_seq` 仍然过拟合，说明问题不是简单来自 item/action/stat 的语义拆分，而是 v7 主干整体更强、更容易记忆。

### 4.5 valid AUC 和 public AUC 目标不完全一致

当前验证集是按 parquet Row Group 切分，可能和平台 public test 分布不完全一致。

如果一个结构只是在 valid 上短暂提升，但 public 不升，就不能保留。最终判断必须以 public AUC 为准。

## 5. 为什么不继续微调 v7 参数

继续微调参数的收益预期较低。

原因：

- 已经试过主要过拟合控制手段。
- 过拟合不是单个模块造成，而是 v7 信息路径整体造成。
- v7 改动面太大，调参空间也大，实验成本高。
- 当前 public AUC 目标明确，原 baseline 更稳。

因此更合理的策略是回到原 HyFormer 主干，在 baseline 上做小范围、可控、低风险改造。

## 6. 后续建议

后续优先路线：

```text
原 baseline 主干
  + 最佳参数
  + 小型 target-aware seq
  + 轻量 domain gate
  + 不重做 backbone
```

优先实验顺序：

1. `baseline + --lr 0.0002 --user_ns_tokens 4 --item_ns_tokens 3`
2. `baseline + use_target_aware_seq`
3. `baseline + use_target_aware_seq + use_seq_domain_gate`
4. 如果过拟合不明显，再尝试轻量 NS modulation

暂时不建议继续：

- 大规模重写 backbone。
- 全量 OneTrans 式序列合并。
- 强输出头，例如 LowRankCrossNet 多层增强。
- 让 NS token 直接读取过长序列。

## 7. 保留的经验

这次失败仍然有价值，至少确认了：

- 高基数 ID 是主要风险源。
- 多轮训练不一定更好，很多配置第 1 轮就是最佳。
- 输出头增强不一定提升 AUC，可能更快记忆。
- 大结构改造必须配合更强的压缩、正则和初始化，否则容易过拟合。
- 对这个比赛，稳健的小改可能比大幅重构更有效。

