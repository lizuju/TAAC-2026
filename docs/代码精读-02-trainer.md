# 代码精读 02：`baseline/trainer.py`

这份文档只讲一件事：

带你把 `trainer.py` 读顺。

如果你现在的状态是：

- 知道模型训练大概有“前向传播、loss、反向传播”
- 但还不熟悉真实项目里的训练循环
- 打开 `trainer.py` 能看懂一些单行代码，但不知道它们为什么这样组织

那就按这份文档往下看。

## 1. 先记住：`trainer.py` 是“训练执行器”

`train.py` 更像总控台，负责准备配置、数据、模型。

`trainer.py` 则负责真正把训练跑起来。

你可以把它理解成：

```text
DataLoader 取数据
    ↓
整理成 ModelInput
    ↓
喂给 model
    ↓
算 loss
    ↓
反向传播
    ↓
更新参数
    ↓
定期验证
    ↓
保存最好模型
```

所以第一次读这个文件时，不要急着纠结每个超参数。

你先抓住一个问题：

“这个类是怎么让模型一轮一轮学起来的？”

## 2. 这个文件只有一个核心类

核心类是：

```python
class PCVRHyFormerRankingTrainer:
```

虽然名字里有 `Ranking`，但这个文件实际做的是二分类训练。

也就是说，每条样本都会得到一个预测分数：

- 越大，模型越认为 label 是 1
- 越小，模型越认为 label 是 0

训练时使用：

- BCE loss
- 或 Focal Loss

验证时关注：

- AUC
- logloss

## 3. 推荐阅读顺序

不要从 `__init__()` 一行一行硬读。

更好的顺序是：

1. `train()`：先看整体训练流程
2. `_train_step()`：再看一次参数更新怎么发生
3. `evaluate()`：看验证集指标怎么计算
4. `_handle_validation_result()`：看 best checkpoint 怎么保存
5. `__init__()`：最后回来看各种成员变量是怎么准备的

原因是：

`__init__()` 里配置很多，第一次看容易迷路。

先看主流程，你会更容易理解这些配置后来在哪里发挥作用。

## 4. `train()` 是主线

`train()` 是这个文件最重要的函数。

它的结构可以简化成这样：

```python
for epoch in range(...):
    for batch in train_loader:
        loss = _train_step(batch)

        if 到了 step 级验证时间:
            evaluate()
            保存最好模型

    evaluate()
    保存最好模型

    if 需要早停:
        break

    if 需要重置稀疏参数:
        重置高基数 Embedding
```

也就是说，它同时管理三件事：

- 训练
- 验证
- checkpoint / early stopping

## 5. 什么是 epoch、step、batch

这三个词是读训练代码的基础。

### batch

一次从 `DataLoader` 里取出来的一小批样本。

模型不会一次吃完整个训练集，而是一批一批吃。

### step

一次参数更新。

在这个文件里，每执行一次：

```python
loss = self._train_step(batch)
```

就完成一个 step。

### epoch

完整遍历一次训练集。

如果训练集被切成 1000 个 batch，那么一个 epoch 里大概有 1000 个 step。

## 6. `_train_step()` 做了什么

`_train_step()` 是“模型真的学了一步”的地方。

核心流程是：

```text
batch 移到 device
    ↓
取出 label
    ↓
清空旧梯度
    ↓
构造 ModelInput
    ↓
model 前向传播得到 logits
    ↓
计算 loss
    ↓
loss.backward()
    ↓
梯度裁剪
    ↓
optimizer.step()
```

这里有两个初学者常见问题。

### 为什么要 zero_grad

PyTorch 的梯度默认会累加。

如果不清空上一轮梯度，当前 batch 的梯度会和之前 batch 的梯度混在一起。

所以每次更新前都要：

```python
self.dense_optimizer.zero_grad()
self.sparse_optimizer.zero_grad()
```

### 为什么训练时用 logits，不先 sigmoid

模型输出的 `logits` 是还没经过 sigmoid 的原始分数。

训练时用的是：

```python
F.binary_cross_entropy_with_logits(logits, label)
```

这个函数内部会自己做 sigmoid，并且数值上更稳定。

所以训练时不要手动先写：

```python
torch.sigmoid(logits)
```

否则容易把 loss 算错或让训练不稳定。

## 7. 为什么有两个 optimizer

这个文件里有一个推荐系统常见设计：

```text
稀疏 Embedding 参数 → Adagrad
普通稠密参数       → AdamW
```

原因可以简单理解为：

- 推荐系统里有大量 ID 类特征，比如用户、物品、类别
- 这些特征通常通过 Embedding 学习
- 很多 Embedding 参数不是每个 batch 都会被更新
- Adagrad 对这种稀疏更新比较友好
- Transformer、MLP 等稠密参数更常用 AdamW

所以代码里会看到：

```python
self.sparse_optimizer = torch.optim.Adagrad(...)
self.dense_optimizer = torch.optim.AdamW(...)
```

如果模型没有提供 `get_sparse_params()`，代码会退化成只用一个 AdamW。

## 8. `_make_model_input()` 是格式转换层

DataLoader 给出的 batch 是一个字典。

模型需要的是 `ModelInput`。

所以 `_make_model_input()` 负责把数据从这种形式：

```python
{
    "user_int_feats": ...,
    "item_int_feats": ...,
    "seq_a": ...,
    "seq_a_len": ...,
    ...
}
```

整理成：

```python
ModelInput(
    user_int_feats=...,
    item_int_feats=...,
    user_dense_feats=...,
    item_dense_feats=...,
    seq_data=...,
    seq_lens=...,
    seq_time_buckets=...,
)
```

你第一次读时，只要知道：

这里不做复杂模型计算，只是在整理输入格式。

## 9. `evaluate()` 怎么算验证指标

验证时不更新参数。

所以它会使用：

```python
with torch.no_grad():
```

这样 PyTorch 不会保存反向传播需要的中间结果，可以节省显存。

验证流程大致是：

```text
遍历 valid_loader
    ↓
每个 batch 得到 logits 和 labels
    ↓
把所有 batch 的结果拼起来
    ↓
sigmoid(logits) 得到概率
    ↓
计算 AUC
    ↓
计算 logloss
```

注意：

AUC 用的是概率。

logloss 用的是 logits。

这是因为 `binary_cross_entropy_with_logits` 本来就要求输入 logits。

## 10. AUC 和 logloss 怎么理解

### AUC

AUC 衡量模型排序能力。

粗略理解：

模型能不能让正样本的分数普遍高于负样本。

AUC 越高越好。

### logloss

logloss 衡量概率预测是否靠谱。

如果模型非常自信但预测错了，logloss 会惩罚得很重。

logloss 越低越好。

这个文件用 AUC 来决定 best checkpoint。

## 11. `_handle_validation_result()` 为什么这么绕

这个函数负责保存最好的模型。

它要解决一个工程问题：

不能留下“看起来像 checkpoint，但其实没有 model.pt”的坏目录。

所以它的顺序很谨慎：

1. 先判断这次 AUC 是否可能刷新最好值。
2. 如果没有刷新，只更新 early stopping 状态。
3. 如果刷新了，准备好新的 best checkpoint 路径。
4. 删除旧的 best checkpoint。
5. 让 `EarlyStopping` 保存新的 `model.pt`。
6. 确认 `model.pt` 存在后，再写 `schema.json`、`ns_groups.json`、`train_config.json`。

你第一次读时不用记住所有细节。

先记住一句话：

这个函数保证磁盘上留下的 best checkpoint 是完整可用的。

## 12. checkpoint 目录里为什么不只保存 `model.pt`

`model.pt` 只包含模型参数。

但真实项目里，光有参数通常不够。

推理时还需要知道：

- 训练时用了什么 schema
- NS token 是怎么分组的
- 训练时用了哪些关键配置

所以这个文件会把这些辅助文件也复制到 checkpoint 目录：

```text
model.pt
schema.json
ns_groups.json
train_config.json
```

这样 checkpoint 拷到别的环境后也更容易复现。

## 13. 稀疏参数重初始化是什么

训练到一定 epoch 后，代码里有一段：

```python
reinit_ptrs = self.model.reinit_high_cardinality_params(...)
```

它的作用是重置一部分高基数稀疏 Embedding。

高基数可以理解为：

某个离散特征的可能取值特别多。

比如：

- 用户 ID
- 商品 ID
- 广告 ID

这些 Embedding 很容易记住训练集里的细节。

重初始化的目的，是减少过拟合风险。

你可以先把它理解成：

“训练到后面，把一部分容易记忆训练集的 Embedding 清掉重新学。”

## 14. 初学者第一遍应该掌握什么

第一遍不需要掌握所有细节。

你只要能回答下面几个问题，就说明已经读懂主线了：

1. `train()` 里一轮训练是怎么跑的？
2. `_train_step()` 里什么时候前向、什么时候反向、什么时候更新参数？
3. `evaluate()` 为什么不需要梯度？
4. AUC 是用来判断什么的？
5. best checkpoint 是什么时候保存的？
6. 为什么 checkpoint 旁边还要保存 schema/config？

## 15. 建议你下一步怎么读

读完 `trainer.py` 后，建议接着读：

1. `model.py`：看 `ModelInput` 进入模型后怎么变成 logits。
2. `dataset.py`：看 batch 字典里的字段是怎么从原始数据构造出来的。
3. `utils.py`：看 `EarlyStopping` 和 `sigmoid_focal_loss` 的具体实现。

顺序不要反过来。

先理解训练循环，再理解模型结构和数据细节，会轻松很多。
