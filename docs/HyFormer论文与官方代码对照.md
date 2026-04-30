# HyFormer 论文与官方代码对照

这份文档对照你提到的论文：

```text
HyFormer: Revisiting the Roles of Sequence Modeling and Feature Interaction in CTR Prediction
```

和当前官方代码：

```text
baseline/kdd_code/tent-rec-chal/model.py
```

结论先说：

```text
官方 baseline 的模型流程基本就是 HyFormer 论文里的核心流程。
```

但它不是完整工业系统版本，而是比赛可运行版本。

有些地方做了简化或参数选择，例如：

```text
论文里强调 LONGER 风格长序列高效编码；
当前 run.sh 默认 seq_encoder_type=transformer。

论文里更偏 semantic grouping；
当前 run.sh 默认 ns_tokenizer_type=rankmixer，也就是自动切块风格。

论文里是工业大规模训练和部署；
当前代码是单机/竞赛 baseline。
```

## 1. 论文核心问题

论文指出传统工业推荐模型常见流程是：

```text
先做长序列建模
再把序列压缩结果和非序列特征做交互
```

也就是：

```text
Long Sequence Modeling
  -> Feature Interaction
```

这个流程的问题是：

```text
1. 序列和非序列特征融合得太晚。
2. query token 信息不足。
3. 序列建模和特征交互是单向流程，不是互相增强。
4. 模型加深后，收益不够高。
```

HyFormer 的核心想法是：

```text
不要把序列建模和特征交互拆成两个阶段。
而是在每一层里交替做：
Query Decoding
Query Boosting
```

## 2. 论文里的 HyFormer 主流程

论文的主流程可以压缩成：

```text
1. Input Tokenization
   把非序列特征变成 NS tokens。

2. Query Generation
   根据 NS tokens 和序列池化摘要生成 query tokens。

3. Sequence Representation Encoding
   对每条行为序列做编码，得到 K/V。

4. Query Decoding
   query tokens 通过 cross-attention 读取行为序列 K/V。

5. Query Boosting
   把 decoded query tokens 和 NS tokens 拼起来，用 MLP-Mixer / RankMixer 风格做 token mixing。

6. 多层堆叠
   更新后的 query tokens 进入下一层，继续读取序列、继续交互。

7. 最终 MLP
   输出 CTR/CVR logit。
```

这和当前代码非常接近。

## 3. 当前代码里的对应关系

## 3.1 Input Tokenization

论文里：

```text
Input Tokenization
把 user/item/context 等非序列特征组织成 tokens。
```

当前代码：

```text
RankMixerNSTokenizer
GroupNSTokenizer
```

代码位置：

```text
model.py:
RankMixerNSTokenizer
GroupNSTokenizer
PCVRHyFormer.__init__()
```

当前默认 `run.sh` 使用：

```bash
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
```

也就是：

```text
用户非序列特征 -> 5 个 user NS token
物品非序列特征 -> 2 个 item NS token
```

每个 NS token 最终维度是：

```text
d_model = 64
```

所以当前形状大致是：

```text
user_ns: [B, 5, 64]
item_ns: [B, 2, 64]
```

再加上 `user_dense` token，当前默认总 NS token 数通常是：

```text
num_ns = 8
```

## 3.2 Query Generation

论文里：

```text
Query Generation = 用非序列全局信息 + 序列池化摘要生成 query tokens。
```

当前代码：

```text
MultiSeqQueryGenerator
```

核心逻辑是：

```python
ns_flat = ns_tokens.view(B, -1)
seq_pooled = masked_mean(seq_tokens)
global_info = concat(ns_flat, seq_pooled)
q_tokens = FFN(global_info)
```

对应论文里的：

```text
Global Info = Concat(non-sequential features, MeanPool(sequence))
Q = FFN(Global Info)
```

这说明官方代码确实按照论文的 Query Generation 思路实现。

当前默认：

```bash
--num_queries 2
```

如果有 4 个序列域：

```text
每个序列域 2 个 query token
总 query token = 2 * 4 = 8
```

## 3.3 Sequence Representation Encoding

论文里 HyFormer 支持三种序列编码方式：

```text
1. Full Transformer Encoding
2. LONGER-style Efficient Encoding
3. Decoder-style Lightweight Encoding / SwiGLU
```

当前代码也对应支持：

```text
TransformerEncoder
LongerEncoder
SwiGLUEncoder
```

代码位置：

```text
create_sequence_encoder()
TransformerEncoder
LongerEncoder
SwiGLUEncoder
```

当前 `train.py` 默认：

```text
seq_encoder_type = transformer
```

也就是说，比赛 baseline 默认偏向：

```text
Full Transformer Encoding
```

不是论文里工业部署时更强调的 LONGER 风格。

如果你后续调参，可以试：

```bash
--seq_encoder_type longer
```

但注意：

```text
longer 会涉及 seq_top_k。
效果和显存要重新测试。
```

## 3.4 Query Decoding

论文里：

```text
Query Decoding = query tokens 去 cross-attention 读取序列 K/V。
```

当前代码：

```text
MultiSeqHyFormerBlock.forward()
```

对应逻辑：

```python
decoded_q_i = self.cross_attns[i](
    q_tokens_list[i],
    next_seqs[i],
    next_masks[i],
)
```

含义：

```text
每个序列域的 query token
去读取这个序列域自己的 sequence tokens
```

这和论文里“每个序列独立 Query Decoding”的思路一致。

## 3.5 Query Boosting

论文里：

```text
Query Boosting = 把 decoded queries 和 NS tokens 拼起来，用 MLP-Mixer 风格 token mixing 做交互。
```

当前代码：

```text
RankMixerBlock
```

核心逻辑：

```python
combined = torch.cat(decoded_qs + [ns_tokens], dim=1)
boosted = self.mixer(combined)
```

其中 `RankMixerBlock.token_mixing()` 是：

```python
Q_split = Q.view(B, T, self.T, self.d_sub)
Q_rewired = Q_split.transpose(1, 2).contiguous()
Q_hat = Q_rewired.view(B, T, D)
```

这就是论文里说的：

```text
MLP-Mixer-style lightweight token-mixing
```

它不是 attention。

它是通过：

```text
reshape
transpose
view
```

把不同 token 的通道子空间重新排列，从而实现信息混合。

后面再接：

```text
LayerNorm
Linear
GELU
Linear
Residual
```

这和论文中的 Query Boosting 非常对应。

## 3.6 多层交替优化

论文强调：

```text
HyFormer 是 Query Decoding 和 Query Boosting 交替堆叠。
```

当前代码：

```python
for block in self.blocks:
    curr_qs, curr_ns, curr_seqs, curr_masks = block(...)
```

也就是说，每一层都做：

```text
Sequence Evolution
Query Decoding
Query Boosting
```

然后把更新后的 query tokens 和 NS tokens 交给下一层。

这就是论文里的 alternating optimization 思路。

## 4. 当前代码和论文的差异

## 4.1 默认序列编码不同

论文里重点提到 LONGER-style efficient encoding。

当前 `run.sh` 默认没有显式设置：

```text
seq_encoder_type
```

所以使用 `train.py` 默认：

```text
transformer
```

这更接近论文里的 Full Transformer Encoding。

## 4.2 当前 NS token 默认是 rankmixer 自动切分

论文 3.3.1 里更强调 semantic grouping。

当前代码支持：

```text
GroupNSTokenizer
```

但当前 `run.sh` 默认用：

```text
RankMixerNSTokenizer
```

也就是：

```text
所有 embedding 拼起来 -> 均匀切成 user_ns_tokens / item_ns_tokens 块
```

这更像自动切分。

这可能是比赛 baseline 为了简单和稳定做的选择。

## 4.3 论文是工业多 GPU 大规模系统

论文里提到：

```text
GPU pooling
Asynchronous AllReduce
64 GPUs cluster
billions samples
```

当前比赛代码没有完整实现这些工业训练系统优化。

当前代码主要是：

```text
单机/竞赛环境可运行版本
```

## 4.4 论文里数据规模远大于比赛数据

论文实验数据是十亿级。

你当前比赛数据大约只有：

```text
200 万样本
```

所以论文里“越大越强”的 scaling 结论，不能直接照搬到比赛。

例如：

```text
论文里更深更大可能有效。
但你这里 num_hyformer_blocks=3 已经变差，而且显存接近 20GB。
```

这说明当前数据规模和显存约束下，不应该盲目放大模型。

## 5. HSTU / InterFormer / MTGR / MLP-Mixer 分别是什么

## 5.1 HSTU

论文把 HSTU 放在统一推荐架构相关工作里。

它代表一种更统一的序列转导推荐范式：

```text
用上下文和候选物品条件化地建模行为序列。
```

你可以把它理解成：

```text
更偏 generative recommendation / sequential transducer 的大模型路线。
```

当前代码没有直接实现 HSTU。

学习价值：

```text
理解推荐系统为什么从“特征工程 + MLP”走向“统一序列建模大模型”。
```

## 5.2 InterFormer

论文里说 InterFormer 引入 learnable interaction tokens，让序列编码器和特征交互网络之间有双向信号交换。

这和 HyFormer 很接近。

区别可以这样理解：

```text
InterFormer：用 interaction tokens 连接异构特征交互。
HyFormer：用 global/query tokens 交替做 Query Decoding 和 Query Boosting。
```

当前代码更像 HyFormer，不是 InterFormer。

学习价值：

```text
理解 interaction token / global token 如何连接不同特征域。
```

## 5.3 MTGR

论文里说 MTGR 会把：

```text
user
behavior
real-time
candidate
```

这些特征都重组为异构 tokens，然后用共享 Transformer-style backbone 统一编码。

可以理解为：

```text
把所有东西都 token 化，然后放进一个统一 Transformer。
```

论文认为 MTGR/OneTrans 这类统一架构的问题是：

```text
token 数量多，计算贵；
不同序列强行合并，可能损失语义差异；
Global Tokens 更容易 attend 到自己，而不是有效吸收具体序列信息。
```

HyFormer 的解决方式是：

```text
不同序列先独立 Query Decoding；
再在 query token 级别做 Query Boosting；
不直接把所有序列粗暴合并。
```

当前官方代码正是这么做的：

```text
每个 seq domain 独立 cross attention
然后 decoded queries + NS tokens 进入 RankMixerBlock
```

## 5.4 MLP-Mixer

MLP-Mixer 原本是视觉领域的 all-MLP 架构。

核心思想是：

```text
不一定非要 attention 才能混合 token 信息；
MLP 也可以做 token mixing 和 channel mixing。
```

HyFormer 借鉴的是 MLP-Mixer 风格的 token mixing。

当前代码里最直接对应的是：

```text
RankMixerBlock.token_mixing()
```

它通过 reshape/transpose 做无参数 token mixing，再用 per-token FFN 做变换。

这也是为什么当前代码里：

```text
d_model 必须能被 T 整除
```

因为它要把每个 token 的 D 维切成 T 个子空间。

## 6. 论文对你当前调参的启发

## 6.1 不要继续加 `num_hyformer_blocks=3`

论文说 HyFormer 具有更好的 scaling。

但这个结论是在：

```text
十亿级数据
大规模 GPU
更完整工业实现
```

上得到的。

你当前实验：

```text
2 层: AUC 0.840874, LogLoss 0.238689, GPU 14788
3 层: AUC 0.839419, LogLoss 0.241250, GPU 19646
1 层: AUC 0.841136, LogLoss 0.237184, GPU 9930
```

说明在当前比赛数据和 20GB 显存下：

```text
1 层更合适。
```

## 6.2 更值得试的是 Query 信息和序列信息

论文 ablation 说明：

```text
Query 里去掉序列池化信息会掉点。
去掉非序列和序列池化信息会掉更多。
```

所以后续更值得研究：

```text
query token 怎么生成
target item 信息是否更直接注入 query
不同 seq domain 是否需要不同 num_queries
```

而不是简单加深 block。

## 6.3 多序列不要轻易合并

论文 ablation 说：

```text
Merge Seq 会降低 AUC。
```

当前代码保留：

```text
seq_a / seq_b / seq_c / seq_d 分开编码
每个序列域独立 query decoding
```

这个设计是有论文依据的。

所以不建议你把所有 seq 直接合并成一个大序列。

## 6.4 可以考虑试 `seq_encoder_type=longer`

当前默认是：

```text
transformer
```

论文里 HyFormer 支持 LONGER-style efficient encoding。

如果你想做一个结构实验，可以在固定：

```text
num_hyformer_blocks=1
train_ratio=0.2
num_epochs=1
```

的条件下试：

```bash
--seq_encoder_type longer
--seq_top_k 50
```

然后和当前 transformer 对比：

```text
AUC
LogLoss
GPU memory
耗时
```

但这个实验风险比普通参数调节大一点，因为 sequence encoder 的行为变了。

## 6.5 可以考虑研究 target-aware query

论文里提到 query 和 candidate item / global features 有关系。

当前代码中 item 信息在 NS token 里，但没有单独把 target item token 明确作为 query 的一部分。

一个可能的后续架构方向是：

```text
让 MultiSeqQueryGenerator 显式接收 item token
用 item token + ns tokens + seq pooled 生成 query
```

这接近 DIN 里的 target-aware interest activation 思路。

但这是代码改造，不是简单调参。

## 7. 这篇论文给当前代码的学习结论

你可以把当前官方代码看成 HyFormer 论文的一个竞赛落地版。

对应关系是：

```text
论文 Input Tokenization
  -> 代码 RankMixerNSTokenizer / GroupNSTokenizer

论文 Query Generation
  -> 代码 MultiSeqQueryGenerator

论文 Sequence Representation Encoding
  -> 代码 TransformerEncoder / LongerEncoder / SwiGLUEncoder

论文 Query Decoding
  -> 代码 CrossAttention

论文 Query Boosting
  -> 代码 RankMixerBlock

论文 HyFormer Layer Stack
  -> 代码 self.blocks + _run_multi_seq_blocks()
```

最重要的理解是：

```text
HyFormer 不是简单 Transformer。
它是把长序列建模和非序列特征交互放进同一个交替堆叠结构里。
```

如果你后续想改架构，最值得先研究的不是“加更多层”，而是：

```text
1. query token 怎么生成
2. NS token 怎么组织
3. sequence encoder 用 transformer 还是 longer
4. target item 信息如何更直接参与 query
```

