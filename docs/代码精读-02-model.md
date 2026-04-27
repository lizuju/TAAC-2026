# 代码精读 02：`baseline/model.py`

这份文档只讲 `baseline/model.py`。

如果你现在的状态是：

- 了解一点 Transformer
- 知道 embedding / attention 的名字
- 但还没有真正手写过推荐模型或序列模型
- 看见 `B, S, L, D` 会混

那建议你按这份文档的顺序看。

## 1. 先记住这个文件的职责

`model.py` 不读 parquet，也不负责训练循环。

它只负责一件事：

把 `dataset.py` 准备好的 batch 张量，计算成一个预测分数。

更具体一点：

```text
用户特征 + 物品特征 + 多路行为序列
    -> PCVRHyFormer
    -> logit
    -> trainer.py 里再算 loss
```

这里的核心模型是 `PCVRHyFormer`。

## 2. 先看懂四个形状字母

读这个文件前，先把这四个字母记住。

- `B`：batch size，一批里有多少条样本。
- `S`：一个序列域里，每一步行为有多少个 side-info 字段。
- `L`：序列长度，也就是最多保留多少步历史。
- `D`：`d_model`，模型内部统一使用的 token 维度。

比如：

```python
seq.shape = [B, S, L]
```

意思是：

```text
第几个样本，当前序列域的第几个字段，第几步历史
```

而：

```python
seq_tokens.shape = [B, L, D]
```

意思是：

```text
第几个样本，第几步历史，这一步历史的向量表示
```

最关键的变化是：

```text
[B, S, L] -> [B, L, D]
```

也就是：

原来是一张“字段 × 历史步”的 id 表，后来变成“一步历史一个 token”的向量序列。

## 3. 建议阅读顺序

第一次不要从 RoPE 或 attention 细节开始。

建议顺序是：

1. `ModelInput`
2. `PCVRHyFormer.forward()`
3. `PCVRHyFormer._embed_seq_domain()`
4. `GroupNSTokenizer` / `RankMixerNSTokenizer`
5. `MultiSeqQueryGenerator`
6. `MultiSeqHyFormerBlock`
7. `TransformerEncoder` / `CrossAttention`
8. `RoPEMultiheadAttention` / `RotaryEmbedding`

原因是：你先看最外层数据流，再回头看每个模块怎么实现。

## 4. `ModelInput` 是模型入口的说明书

`ModelInput` 是 `trainer.py` 传给模型的结构化输入。

里面包含：

- `user_int_feats`
- `item_int_feats`
- `user_dense_feats`
- `item_dense_feats`
- `seq_data`
- `seq_lens`
- `seq_time_buckets`

其中最难的是这三个：

```python
seq_data: {domain: tensor [B, S, L]}
seq_lens: {domain: tensor [B]}
seq_time_buckets: {domain: tensor [B, L]}
```

你可以这样理解：

- `seq_data["seq_d"]`：保存 seq_d 的历史行为字段 id。
- `seq_lens["seq_d"]`：每条样本真实有多少步 seq_d 历史。
- `seq_time_buckets["seq_d"]`：每一步历史距离当前样本时间有多远。

## 5. `PCVRHyFormer.forward()` 是主线

第一次读模型时，优先看 `forward()`。

它的主流程是：

```text
1. user/item 非序列特征 -> NS token
2. 每个 seq domain -> sequence token
3. NS token + sequence token -> query token
4. 多层 HyFormer block 更新 token
5. 汇总 query token -> 分类头 -> logit
```

这里的 `logit` 还不是概率。

训练时 `trainer.py` 会把它交给 `binary_cross_entropy_with_logits`。
推理时一般会再过 `sigmoid` 变成概率。

## 6. 什么是 NS token

NS 是 Non-Sequence 的缩写。

它表示“不带时间顺序的特征”，比如：

- 用户离散特征
- 物品离散特征
- 用户 dense 特征

模型不会直接把这些特征原样塞进 Transformer，而是先把它们变成 token。

这份代码里有两种 tokenizer。

### `GroupNSTokenizer`

规则是：

```text
一组特征 -> 一个 NS token
```

每个特征先做 embedding。
如果一个特征是多值特征，就先对多个 id 的 embedding 做平均。
同一组的多个特征 embedding 拼起来，再投影成 `d_model` 维。

### `RankMixerNSTokenizer`

规则是：

```text
所有特征 embedding 先整体拼接 -> 再切成固定数量的 NS token
```

这也是 `run.sh` 默认使用的模式。

好处是：

token 数量可以通过 `user_ns_tokens` 和 `item_ns_tokens` 控制，不一定等于特征组数量。

## 7. `_embed_seq_domain()` 是理解 seq 的关键

这个函数输入：

```python
seq.shape = [B, S, L]
```

比如一个样本的某个序列域可以想成：

```python
[
  [101, 305, 888, 0],  # 字段0，例如商品id
  [7,   9,   7,   0],  # 字段1，例如类目id
  [21,  22,  21,  0],  # 字段2，例如品牌id
]
```

这表示：

- 有 3 个字段
- 最多 4 步历史
- 最后一位 0 是 padding

函数内部做的事情是：

```text
每个字段单独 embedding:
[B, L] -> [B, L, emb_dim]

多个字段拼接:
S 个 [B, L, emb_dim] -> [B, L, S * emb_dim]

投影到统一维度:
[B, L, S * emb_dim] -> [B, L, D]

加时间 bucket embedding:
[B, L, D] + [B, L, D] -> [B, L, D]
```

所以最后输出：

```python
token_emb.shape = [B, L, D]
```

这就是 Transformer 喜欢的格式：

```text
batch, sequence_length, hidden_dim
```

## 8. `MultiSeqQueryGenerator` 在生成问题

query token 可以理解成模型主动提出的问题。

每个序列域都会生成自己的 query token。

比如面对 `seq_d`，模型先生成几个 query token，然后这些 query 会去读 `seq_d` 的历史 token。

生成 query 时，它会看两类信息：

- 所有 NS token，也就是非序列上下文
- 当前序列域的平均池化表示

所以 query 不是固定参数，而是根据当前样本动态生成的。

## 9. `MultiSeqHyFormerBlock` 是核心 block

每一层 HyFormer block 做三步。

### 第一步：Sequence Evolution

每个序列域先独立更新自己的 sequence token。

这里用的编码器可能是：

- `SwiGLUEncoder`
- `TransformerEncoder`
- `LongerEncoder`

由参数 `seq_encoder_type` 决定。

### 第二步：Query Decoding

每个序列域的 query token 通过 `CrossAttention` 去读取自己的 sequence token。

你可以理解成：

```text
query token 问问题
sequence token 提供答案
```

输出是更新后的 query token。

### 第三步：Query Boosting

把所有序列域的 query token 和 NS token 拼在一起，送进 `RankMixerBlock`。

这一步让不同序列域之间、序列和非序列特征之间交换信息。

## 10. 三种序列编码器怎么理解

### `SwiGLUEncoder`

轻量版本。

它不做 attention，只对每个时间步的 token 做前馈变换。

优点：

- 快
- 省显存

缺点：

- 序列内时间步之间交互弱

### `TransformerEncoder`

标准 self-attention 版本。

每个时间步都能看同一条序列里的其他时间步。

优点：

- 表达能力强

缺点：

- 长序列显存开销大

### `LongerEncoder`

为长序列准备。

如果序列长度超过 `top_k`，它会先选最近的 `top_k` 个有效 token，再通过 cross-attention 读取完整序列。

优点：

- 能压缩长序列
- 显存更可控

缺点：

- 逻辑比普通 Transformer 更复杂

## 11. RoPE 先知道作用就够了

`RotaryEmbedding` 和 `RoPEMultiheadAttention` 负责位置编码。

初学阶段你先不用推公式。

你只要知道：

attention 本身看的是 token 内容，但不知道每个 token 在序列中的位置。
RoPE 就是把“位置”编码进 Q/K 向量里，让模型知道顺序。

在这个 baseline 里，`use_rope=False` 是默认配置，所以你可以晚一点再深挖这部分。

## 12. `emb_dim` 和 `d_model` 不要混

这两个参数默认都是 64，但含义不同。

### `emb_dim`

每个原始离散字段查 embedding 后的维度。

例如：

```text
商品 id -> 64 维向量
类目 id -> 64 维向量
品牌 id -> 64 维向量
```

### `d_model`

模型内部统一 token 维度。

多个字段 embedding 拼起来之后，会被投影到 `d_model`。

比如：

```text
3 个字段，每个 emb_dim=64
拼接后是 192 维
再投影成 d_model=64 维
```

## 13. `padding` 为什么重要

不同用户历史长度不一样。

有人有 3 步历史，有人有 300 步历史。

为了放进同一个 batch，dataset.py 会把它们补齐到同一个 `L`。

补出来的位置就是 padding，通常值是 0。

模型里 `_make_padding_mask()` 会告诉 attention：

```text
这些位置是补出来的，不要看。
```

如果不做 mask，模型会把假数据当真，训练结果会变差。

## 14. 你第一次读这个文件的最短路径

如果你只想快速建立整体理解，先读这几个函数：

1. `ModelInput`
2. `PCVRHyFormer.forward()`
3. `_embed_seq_domain()`
4. `RankMixerNSTokenizer.forward()`
5. `MultiSeqHyFormerBlock.forward()`

第一遍只追形状，不追公式。

尤其记住这条链：

```text
dataset.py 输出:
seq_data[domain] = [B, S, L]

model.py 里:
_embed_seq_domain() -> [B, L, D]

HyFormer block:
sequence token + query token + NS token 交互

最后:
query token 汇总 -> [B, D] -> logit
```

## 15. 和前面文件的连接关系

`dataset.py` 负责把原始 parquet 变成：

```python
{
    "user_int_feats": ...,
    "user_dense_feats": ...,
    "item_int_feats": ...,
    "seq_a": ...,
    "seq_a_len": ...,
    "seq_a_time_bucket": ...,
    ...
}
```

`trainer.py` 负责把这个 batch 组装成 `ModelInput`。

`model.py` 负责接收 `ModelInput`，算出 logits。

所以三者关系是：

```text
dataset.py -> trainer.py -> model.py
```

这条线看顺之后，再去看 attention 和 RankMixer 的细节会轻松很多。

## 16. 下一阶段应该看什么

你现在已经看完第一阶段：知道 `model.py` 的主线。

下一阶段不要马上去推公式，而是继续追三个问题：

1. `query token` 到底怎么从样本里生成？
2. `query token` 怎么读取长序列？
3. 多个序列域和 NS token 怎么交换信息？

对应代码顺序是：

1. `MultiSeqQueryGenerator.forward()`
2. `MultiSeqHyFormerBlock.forward()`
3. `CrossAttention.forward()`
4. `RankMixerBlock.forward()`
5. `RoPEMultiheadAttention.forward()`

先把前 4 个看顺，最后再看 RoPE 和底层 attention。

## 17. 精读 `MultiSeqQueryGenerator.forward()`

这个函数的作用是：

```text
为每个序列域生成 query token。
```

你可以把 query token 理解成：

```text
模型派出去读取历史序列的几个“阅读器”
```

比如 `seq_d` 有 512 步历史，如果 `num_queries=2`，那就是：

```text
512 步历史
    -> 生成 2 个 query token
    -> 后面用这 2 个 query 去读 512 步历史
```

注意：这 2 个 query 不是从数据里自然来的，而是超参数 `num_queries` 决定的。

### 17.1 输入是什么

```python
ns_tokens
```

形状：

```python
[B, M, D]
```

含义：

- `B`：batch size
- `M`：NS token 数量
- `D`：d_model

例如：

```python
[B, 8, 64]
```

表示每条样本有 8 个非序列 token，每个 token 是 64 维。

```python
seq_tokens_list
```

这是多个序列域的列表。

比如：

```python
[
    seq_a_tokens,  # [B, 256, D]
    seq_b_tokens,  # [B, 256, D]
    seq_c_tokens,  # [B, 512, D]
    seq_d_tokens,  # [B, 512, D]
]
```

```python
seq_padding_masks
```

也是一个列表。

每个 mask 形状是：

```python
[B, L_i]
```

其中：

```text
True  = padding 位置
False = 真实历史位置
```

### 17.2 为什么要先做平均池化

代码里有：

```python
valid_mask = ~seq_padding_masks[i]
seq_sum = (seq_tokens_list[i] * valid_mask_expanded).sum(dim=1)
seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)
seq_pooled = seq_sum / seq_count
```

这一步是在给当前序列做一个粗略摘要。

假设某条样本的 `seq_d` 真实只有 3 步：

```text
真实, 真实, 真实, padding, padding
```

那它只平均前三个真实 token，不平均后面的 padding。

最后得到：

```python
seq_pooled.shape = [B, D]
```

你可以理解成：

```text
当前序列域的大概情况
```

这个摘要不是最终结果，只是用来生成 query。

### 17.3 为什么要拼上 NS token

代码里有：

```python
ns_flat = ns_tokens.view(B, -1)
global_info = torch.cat([ns_flat, seq_pooled], dim=-1)
```

`ns_flat` 是把所有 NS token 摊平成一个长向量。

如果：

```python
ns_tokens.shape = [B, 8, 64]
```

那么：

```python
ns_flat.shape = [B, 512]
```

再拼上：

```python
seq_pooled.shape = [B, 64]
```

得到：

```python
global_info.shape = [B, 576]
```

为什么要这样做？

因为 query token 不应该只看序列本身，也应该看当前样本的用户/物品上下文。

比如：

```text
同样的历史行为，对不同用户、不同物品，重要性可能不一样。
```

所以生成 query 时，要同时参考：

- 用户/物品非序列特征
- 当前序列自己的大概摘要

### 17.4 为什么每个 query 用一个 FFN

代码里：

```python
queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
q_tokens = torch.stack(queries, dim=1)
```

如果 `num_queries=2`，那这里就有 2 个 FFN。

每个 FFN 都输出：

```python
[B, D]
```

最后 stack 成：

```python
[B, 2, D]
```

为什么不用一个 query？

因为一个 query 只能提取一种摘要。

两个 query 可以学习不同角度的信息，比如你可以直观理解成：

```text
query 1：更关注近期强相关行为
query 2：更关注长期偏好或另一类模式
```

这只是帮助理解的说法，真实含义由训练自动学出来。

## 18. 精读 `MultiSeqHyFormerBlock.forward()`

这个函数是一层 HyFormer block。

你可以把它理解成：

```text
一层信息交换层
```

输入有三类：

```text
sequence token：历史本身
query token：读取历史的摘要器
NS token：用户/物品静态上下文
```

它做 4 件事：

1. 每条序列先自己内部更新。
2. query token 去读取对应序列。
3. 所有 query token 和 NS token 拼起来。
4. RankMixer 让这些 token 互相混合。

### 18.1 第一步：Sequence Evolution

代码：

```python
result = self.seq_encoders[i](
    seq_tokens_list[i],
    seq_padding_masks[i],
    rope_cos=rc,
    rope_sin=rs,
)
```

这一步对每个序列域单独做。

比如有四个序列：

```text
seq_a
seq_b
seq_c
seq_d
```

那就是：

```text
seq_a 自己更新
seq_b 自己更新
seq_c 自己更新
seq_d 自己更新
```

如果当前 `seq_encoder_type='transformer'`，这一步就是让同一条历史里的不同时间步互相看见。

输入输出形状一般都是：

```python
[B, L_i, D] -> [B, L_i, D]
```

如果用 `LongerEncoder`，长序列可能被压缩成：

```python
[B, L_i, D] -> [B, top_k, D]
```

### 18.2 第二步：Query Decoding

代码：

```python
decoded_q_i = self.cross_attns[i](
    q_tokens_list[i],
    next_seqs[i],
    next_masks[i],
    rope_cos=rc,
    rope_sin=rs,
)
```

这里是 query token 去读序列 token。

形状例子：

```python
q_tokens_list[i] = [B, 2, D]
next_seqs[i]     = [B, 512, D]
```

CrossAttention 输出：

```python
decoded_q_i = [B, 2, D]
```

也就是：

```text
2 个 query token 从 512 步历史里读取信息，但输出仍然是 2 个 token。
```

这就是为什么 query token 可以压缩长历史。

### 18.3 第三步：Token Fusion

代码：

```python
combined = torch.cat(decoded_qs + [ns_tokens], dim=1)
```

假设：

```text
序列域数量 S = 4
每个序列域 query 数 Nq = 2
NS token 数 Nns = 8
```

那么：

```text
query token 总数 = 4 * 2 = 8
NS token 总数 = 8
combined token 总数 = 16
```

形状：

```python
combined.shape = [B, 16, D]
```

拼接顺序是：

```text
seq_a query
seq_b query
seq_c query
seq_d query
NS tokens
```

### 18.4 第四步：Query Boosting

代码：

```python
boosted = self.mixer(combined)
```

`self.mixer` 是 `RankMixerBlock`。

它的作用是：

```text
让所有 query 摘要和 NS token 互相交换信息。
```

为什么要交换？

因为最终预测不是只看某一条序列，而是要综合：

- 用户静态特征
- 物品静态特征
- seq_a 摘要
- seq_b 摘要
- seq_c 摘要
- seq_d 摘要

比如：

```text
物品特征可能决定应该重视哪类历史行为。
用户特征可能决定某些序列行为是否可靠。
不同序列域之间可能互相补充。
```

所以它们需要放在一起混合。

### 18.5 为什么最后还要拆回去

代码：

```python
next_q_list.append(boosted[:, offset:offset + Nq, :])
next_ns = boosted[:, offset:, :]
```

前面拼起来是为了混合。

但下一层 HyFormer block 仍然需要这种结构：

```text
每个序列域自己的 query token
共享 NS token
每个序列域自己的 sequence token
```

所以混合完以后，要拆回去。

如果：

```python
boosted.shape = [B, 16, D]
Nq = 2
S = 4
```

拆分结果是：

```python
next_q_list[0] = boosted[:, 0:2, :]   # seq_a query
next_q_list[1] = boosted[:, 2:4, :]   # seq_b query
next_q_list[2] = boosted[:, 4:6, :]   # seq_c query
next_q_list[3] = boosted[:, 6:8, :]   # seq_d query
next_ns        = boosted[:, 8:, :]    # NS token
```

## 19. 精读 `CrossAttention`

`CrossAttention` 的作用是：

```text
让 query token 读取 sequence token。
```

这里的 query、key、value 分别是：

```text
query = query token
key   = sequence token
value = sequence token
```

所以它不是序列内部自己看自己，而是：

```text
少量 query 去读取一整条历史序列
```

### 19.1 为什么输出长度等于 query 数量

如果：

```python
query.shape = [B, 2, D]
key.shape   = [B, 512, D]
value.shape = [B, 512, D]
```

那么输出是：

```python
[B, 2, D]
```

原因是 attention 的输出长度跟 query 长度一致。

直观理解：

```text
2 个 query 各自读完整个 512 步历史
每个 query 得到一个更新后的向量
所以最后仍然是 2 个向量
```

这就是“长序列被少量 query 摘要”的关键。

## 20. 精读 `RankMixerBlock`

`RankMixerBlock` 接收：

```python
combined.shape = [B, T, D]
```

其中：

```text
T = num_queries * num_sequences + num_ns
```

在当前默认配置下：

```text
num_queries = 2
num_sequences = 4
num_ns = 8
T = 2 * 4 + 8 = 16
```

如果：

```text
d_model = 64
```

那么：

```text
64 % 16 == 0
```

这就是为什么当前配置能使用 `rank_mixer_mode='full'`。

### 20.1 RankMixer 在混什么

它混的是这些 token：

```text
seq_a query
seq_b query
seq_c query
seq_d query
NS tokens
```

注意它不直接混 512 步原始历史。

长历史已经先被 query token 摘要了。

RankMixer 混的是摘要之后的 token 和非序列 token。

### 20.2 为什么这一步重要

如果没有这一步，各个序列域的 query 可能只理解自己的序列。

有了 RankMixer 之后：

```text
seq_a 的摘要可以影响 seq_d 的摘要
item 特征可以影响所有序列摘要
user 特征也可以参与最终融合
```

所以这是跨域信息融合的位置。

## 21. 你现在应该如何继续读代码

现在你已经可以按这个顺序继续读：

1. 回到 `PCVRHyFormer.forward()`，从上到下再读一遍。
2. 进入 `MultiSeqQueryGenerator.forward()`，确认 query 怎么生成。
3. 进入 `MultiSeqHyFormerBlock.forward()`，确认一层 block 怎么交换信息。
4. 进入 `CrossAttention.forward()`，确认 query 怎么读 sequence。
5. 进入 `RankMixerBlock.forward()`，确认所有摘要 token 怎么混合。

每读一个函数，只问三个问题：

```text
输入形状是什么？
输出形状是什么？
这一步是在压缩信息、读取信息，还是融合信息？
```

不要一开始就问“公式为什么这样”。

先把数据流看顺。

## 22. 一个完整形状例子

假设：

```text
B = 256
D = 64
num_sequences = 4
num_queries = 2
num_ns = 8
seq_a_len = 256
seq_b_len = 256
seq_c_len = 512
seq_d_len = 512
```

进入模型后：

```text
NS tokens:
[256, 8, 64]
```

序列 tokens：

```text
seq_a: [256, 256, 64]
seq_b: [256, 256, 64]
seq_c: [256, 512, 64]
seq_d: [256, 512, 64]
```

query tokens：

```text
seq_a query: [256, 2, 64]
seq_b query: [256, 2, 64]
seq_c query: [256, 2, 64]
seq_d query: [256, 2, 64]
```

HyFormer block 里拼起来：

```text
all query tokens: 4 * 2 = 8 个
NS tokens: 8 个
combined: [256, 16, 64]
```

多层 HyFormer 后汇总 query：

```text
all_q: [256, 8, 64]
flatten: [256, 512]
output_proj: [256, 64]
classifier: [256, 1]
```

最后 `[256, 1]` 就是这一批 256 条样本的 logits。

## 23. 现阶段先不要深挖的部分

下面这些可以晚一点再看：

- RoPE 公式细节
- `rotate_half`
- `scaled_dot_product_attention` 的底层实现
- Xavier 初始化的数学推导
- RankMixer 论文里的理论解释

现在最重要的是：

```text
能从 dataset.py 的 batch，一路追到 model.py 的 logits。
```

等这条线完全顺了，再去看数学细节会更有效。

## 24. 第三阶段：开始补 QKV 和模块细节

你已经完成前两阶段，现在可以继续往下看更细的模块。

这一阶段的目标不是背公式，而是能回答这些问题：

1. Q、K、V 分别是什么？
2. CrossAttention 为什么可以用少量 query 读长序列？
3. RankMixer 为什么不用 attention 也能混 token？
4. 最后为什么只拿 query token 做分类？

建议继续按这个顺序：

1. `CrossAttention`
2. `RoPEMultiheadAttention.forward()`
3. `RankMixerBlock.token_mixing()`
4. `PCVRHyFormer._run_multi_seq_blocks()`
5. `PCVRHyFormer.forward()` 的最后分类部分

## 25. 用白话理解 Q、K、V

Transformer 里的 Q、K、V 可以先这样理解：

```text
Q = 我想找什么
K = 每份资料的标签/目录
V = 每份资料的真实内容
```

attention 做的事情是：

```text
用 Q 和每个 K 算匹配程度
再根据匹配程度，对 V 做加权求和
```

所以它不是简单平均，而是“带权重地读取信息”。

### 25.1 一个生活化例子

假设你有 5 条历史行为：

```text
历史1
历史2
历史3
历史4
历史5
```

现在有一个 query：

```text
我想找和当前预测最相关的历史
```

这个 query 会和 5 条历史各自算分数。

可能得到：

```text
[0.05, 0.10, 0.70, 0.10, 0.05]
```

这表示模型主要关注历史3。

然后它用这些权重去加权历史内容，得到一个新的向量。

这个新的向量就是：

```text
query 读完整条历史后得到的结果
```

## 26. Self-Attention 和 Cross-Attention 的区别

你需要区分这两种 attention。

### 26.1 Self-Attention

Self-Attention 是：

```text
Q = sequence
K = sequence
V = sequence
```

意思是：

```text
序列里的每一步，都去看同一条序列里的所有步骤。
```

如果输入是：

```python
[B, 512, D]
```

输出通常还是：

```python
[B, 512, D]
```

因为有 512 个 Q，每个时间步都是一个 Q。

### 26.2 Cross-Attention

Cross-Attention 是：

```text
Q = query token
K = sequence token
V = sequence token
```

意思是：

```text
少量 query 去读一整条历史序列。
```

如果：

```python
Q = [B, 2, D]
K = [B, 512, D]
V = [B, 512, D]
```

输出就是：

```python
[B, 2, D]
```

为什么输出是 2？

因为 attention 的输出长度跟 Q 的长度一致。

这里有 2 个 query，所以输出就是 2 个更新后的 query。

### 26.3 放回这个模型里

在 `MultiSeqHyFormerBlock.forward()` 里：

```python
decoded_q_i = self.cross_attns[i](
    q_tokens_list[i],
    next_seqs[i],
    next_masks[i],
    ...
)
```

实际含义是：

```text
q_tokens_list[i] = Q
next_seqs[i]     = K
next_seqs[i]     = V
```

所以这一步是在做：

```text
当前序列域的 query token 去读取当前序列域的历史 token。
```

## 27. 精读 `RoPEMultiheadAttention.forward()`

`CrossAttention` 本身只是包装。

真正的 QKV 计算在 `RoPEMultiheadAttention.forward()` 里。

它大概做 6 步。

### 27.1 第一步：线性投影出 Q/K/V

代码逻辑是：

```python
Q = self.W_q(query)
K = self.W_k(key)
V = self.W_v(value)
```

输入原来都是 token 向量。

线性层会把它们变成 attention 专用的 Q/K/V 表示。

形状通常是：

```text
query: [B, Lq, D] -> Q: [B, Lq, D]
key:   [B, Lk, D] -> K: [B, Lk, D]
value: [B, Lk, D] -> V: [B, Lk, D]
```

这里：

- `Lq` 是 query 长度
- `Lk` 是被读取序列长度

在 CrossAttention 里可能是：

```text
Lq = 2
Lk = 512
```

### 27.2 第二步：拆成多头

代码逻辑是：

```python
Q = Q.view(B, Lq, num_heads, head_dim).transpose(1, 2)
```

如果：

```text
D = 64
num_heads = 4
```

那么：

```text
head_dim = 64 / 4 = 16
```

形状从：

```python
[B, Lq, 64]
```

变成：

```python
[B, 4, Lq, 16]
```

意思是：

```text
把一个 64 维 attention 分成 4 个小 attention 头，每个头 16 维。
```

多头的直观意义是：

```text
不同头可以从不同角度读取信息。
```

### 27.3 第三步：可选 RoPE

如果启用了 RoPE，就会对 Q/K 加位置信息。

当前 baseline 默认：

```python
use_rope = False
```

所以你可以先不深挖这里。

先记住：

```text
RoPE 是给 attention 注入位置顺序信息的。
```

### 27.4 第四步：处理 padding mask

序列里有 padding。

padding 是补出来的假历史，不能被 attention 当成真实历史。

所以代码会把：

```python
key_padding_mask
```

转换成 PyTorch attention 需要的格式。

核心目的只有一个：

```text
让 query 不要看 padding 位置。
```

### 27.5 第五步：真正计算 attention

代码使用：

```python
F.scaled_dot_product_attention(Q, K, V, ...)
```

你可以把它理解成：

```text
Q 和 K 算匹配分数
分数经过 softmax 变成权重
权重对 V 做加权求和
```

输出形状是：

```python
[B, num_heads, Lq, head_dim]
```

### 27.6 第六步：拼回 D 维

多头 attention 输出后，会再拼回：

```python
[B, Lq, D]
```

在 CrossAttention 里，如果 Lq=2，最终就是：

```python
[B, 2, D]
```

这就是 query 读取序列后的结果。

## 28. 精读 `RankMixerBlock.token_mixing()`

前面 CrossAttention 已经让每个序列域的 query 读取了自己的历史。

接下来还需要让不同序列域之间、序列摘要和 NS token 之间交换信息。

这就是 `RankMixerBlock` 的作用。

输入：

```python
Q.shape = [B, T, D]
```

这里：

```text
T = 所有 query token 数 + NS token 数
```

你的配置里大概是：

```text
num_queries = 2
num_sequences = 4
num_ns = 8
T = 2 * 4 + 8 = 16
D = 64
```

所以：

```python
Q.shape = [B, 16, 64]
```

### 28.1 为什么要求 `d_model % T == 0`

在 full 模式下：

```python
self.d_sub = d_model // n_total
```

如果：

```text
d_model = 64
T = 16
```

那么：

```text
d_sub = 4
```

这表示每个 token 的 64 维会被拆成 16 个小块，每块 4 维。

如果 64 不能被 T 整除，就没法平均拆块。

### 28.2 `view` 在做什么

代码：

```python
Q_split = Q.view(B, T, self.T, self.d_sub)
```

形状变化：

```python
[B, 16, 64] -> [B, 16, 16, 4]
```

含义是：

```text
每个 token 的 64 维，被拆成 16 个小片段。
```

### 28.3 `transpose` 在做什么

代码：

```python
Q_rewired = Q_split.transpose(1, 2).contiguous()
```

原来维度可以理解成：

```text
[B, token编号, 通道小块编号, 每块维度]
```

交换后变成：

```text
[B, 通道小块编号, token编号, 每块维度]
```

这一步会把不同 token 的小片段重新排列到一起。

所以它没有像 attention 一样算相似度，但确实让 token 之间交换了一部分通道信息。

### 28.4 一个最小例子

真实配置太大，我们用小例子：

```text
T = 2
D = 4
d_sub = 2
```

两个 token：

```python
token0 = [a1, a2, a3, a4]
token1 = [b1, b2, b3, b4]
```

拆成小块：

```python
token0 -> [a1, a2] [a3, a4]
token1 -> [b1, b2] [b3, b4]
```

重排后可以直观理解成：

```python
new_token0 = [a1, a2, b1, b2]
new_token1 = [a3, a4, b3, b4]
```

新的 token 已经包含了多个原 token 的信息。

这就是 token mixing。

### 28.5 和 attention 的区别

Attention 是：

```text
动态计算 token 之间的相似度，再按权重加权求和。
```

RankMixer 的 token mixing 是：

```text
固定地重排 token 的通道片段，让信息交换。
```

所以它更简单，计算成本也低一些。

## 29. `RankMixerBlock.forward()` 后半段

`token_mixing()` 只是第一步。

后面还有一个 FFN：

```python
x = self.norm(Q_hat)
x = self.fc1(x)
x = F.gelu(x)
x = self.dropout(x)
Q_e = self.fc2(x)
```

这一步对每个 token 做非线性变换。

形状保持：

```python
[B, T, D] -> [B, T, D]
```

然后：

```python
Q_boost = Q + Q_e
```

这是 residual connection。

意思是：

```text
保留原来的 Q，同时加上模型学出来的增量。
```

这样训练更稳定，也不容易把原始信息破坏掉。

## 30. 精读 `_run_multi_seq_blocks()`

这个函数负责把多层 HyFormer block 串起来。

如果：

```python
num_hyformer_blocks = 2
```

那它就会跑两层：

```text
第1层 HyFormer block
第2层 HyFormer block
```

每一层都会更新：

```text
query token
NS token
sequence token
padding mask
```

### 30.1 为什么最后只汇总 query token

函数最后做：

```python
all_q = torch.cat(curr_qs, dim=1)
output = all_q.view(B, -1)
output = self.output_proj(output)
```

这里没有直接摊平所有 sequence token。

原因是：

```text
sequence token 可能很长，比如 512 步。
query token 是序列被读取后的少量摘要。
```

所以最终分类主要使用 query token。

如果：

```text
num_sequences = 4
num_queries = 2
D = 64
```

那么：

```python
all_q.shape = [B, 8, 64]
```

摊平后：

```python
[B, 512]
```

再投影：

```python
[B, 64]
```

这个 `[B, 64]` 就是最终综合表示。

## 31. 最后的分类头

`PCVRHyFormer.forward()` 最后：

```python
logits = self.clsfier(output)
```

其中：

```python
output.shape = [B, D]
```

分类头输出：

```python
logits.shape = [B, action_num]
```

当前任务是二分类，所以：

```python
action_num = 1
```

最后：

```python
logits.shape = [B, 1]
```

注意：

```text
logit 不是概率。
```

训练时用：

```python
binary_cross_entropy_with_logits
```

它会在内部处理 sigmoid。

推理时如果要概率，通常再做：

```python
prob = sigmoid(logit)
```

## 32. 第三阶段结束后，你应该能回答的问题

读完这一阶段后，你应该能回答：

1. 为什么 CrossAttention 的输出长度跟 query 数量一致？
2. 为什么 512 步历史可以被 2 个 query token 读取？
3. RankMixer 和 attention 的区别是什么？
4. 为什么 `d_model % T == 0` 对 full RankMixer 很重要？
5. 为什么最后分类用 query token 汇总，而不是摊平所有序列 token？

如果这些问题还不稳，就回到对应章节再看一遍。

现在你已经可以开始读 `trainer.py`。

原因是：

```text
model.py 告诉你 logits 怎么来。
trainer.py 会告诉你 logits 怎么变成 loss、怎么反向传播、怎么保存模型。
```
