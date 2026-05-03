# 代码精读 01：`baseline/train.py`

这份文档只讲一件事：

带你把 `train.py` 读顺。

如果你现在的状态是：

- 学过一点 Transformer
- 还没真正手写过训练工程
- 打开 `train.py` 能看懂单行代码，但抓不住整体

那就按这份文档往下看。

## 1. 先记住：`train.py` 不是“模型实现”，而是“总控台”

`train.py` 本身不做复杂数学计算。

它的职责更像总控台，把下面几件事串起来：

1. 接收配置
2. 构建数据集
3. 构建模型
4. 构建训练器
5. 启动训练

所以你第一次看它时，不要纠结每个参数的意义。

你先只回答一个问题：

“这个文件是怎么把数据、模型、训练循环接起来的？”

## 2. 先看执行顺序，不要先看细节

这个文件真正的执行入口在最后：

```python
if __name__ == "__main__":
    main()
```

也就是说，程序启动后最重要的是 `main()`。

建议你的第一遍阅读顺序是：

1. `main()`
2. `parse_args()`
3. `build_feature_specs()`

不是反过来。

原因很简单：

- `main()` 负责主流程
- `parse_args()` 只是给主流程提供配置
- `build_feature_specs()` 只是一个辅助函数

## 3. 这个文件里只有 3 个核心函数

### `build_feature_specs()`

作用：

把数据集里的 schema 信息整理成模型更容易消费的格式。

输出的每一项长这样：

```python
(vocab_size, offset, length)
```

你可以这样理解：

- `vocab_size`：这个离散特征有多大的取值空间
- `offset`：它在展平后的大向量里从哪里开始
- `length`：它占多少列

为什么模型需要这个？

因为推荐系统里的离散特征经常不是“一个字段一列”这么简单。

有些特征可能是：

- 单值 id
- 多值 id 列表
- 展平后占多列的特征

模型在建 Embedding 或做分组时，需要知道这些结构信息。

### `parse_args()`

作用：

把命令行参数和环境变量整理成一个统一的 `args` 对象。

你可以把它理解成：

“训练配置收集器”

### `main()`

作用：

把整个训练运行起来。

你几乎可以把它当成：

“从零开始拼装训练工程的剧本”

## 4. `parse_args()` 怎么看才不乱

第一次看参数，最容易被一大串 `add_argument()` 吓到。

正确方法不是逐行硬看，而是先按类别分。

这个函数里的参数大致分成 6 类。

### 第一类：路径参数

最前面这几个：

- `data_dir`
- `schema_path`
- `ckpt_dir`
- `log_dir`
- `tf_events_dir`

它们决定：

- 数据在哪
- schema 在哪
- 模型权重存哪
- 日志存哪
- TensorBoard 存哪

你第一次要特别记住一件事：

这里支持环境变量覆盖。

也就是后面这几行：

```python
args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH', args.tf_events_dir)
```

意思是：

命令行没有显式传的时候，可以从环境变量里拿。

### 第二类：训练超参数

例如：

- `batch_size`
- `lr`
- `num_epochs`
- `patience`
- `seed`
- `device`

这些是“训练怎么跑”的最基础控制项。

你第一次不用全背，只要先知道：

- `batch_size`：一次喂多少样本
- `lr`：学习率
- `num_epochs`：最多训练多少轮
- `patience`：早停容忍次数

### 第三类：数据管道参数

例如：

- `num_workers`
- `buffer_batches`
- `train_ratio`
- `valid_ratio`
- `eval_every_n_steps`
- `seq_max_lens`

这类参数控制的是：

- DataLoader 并行度
- 数据打乱方式
- 训练/验证切分
- 序列截断长度

其中 `seq_max_lens` 很重要，因为它直接影响序列输入长度。

默认值是：

```text
seq_a:256,seq_b:256,seq_c:512,seq_d:512
```

也就是说，不同序列域的最大长度不一样。

### 第四类：模型超参数

例如：

- `d_model`
- `emb_dim`
- `num_queries`
- `num_hyformer_blocks`
- `num_heads`
- `seq_encoder_type`
- `hidden_mult`
- `dropout_rate`
- `seq_top_k`
- `seq_causal`
- `use_time_buckets`
- `rank_mixer_mode`
- `use_rope`

这些参数控制的是模型结构。

你第一次只要先重点认识下面几个：

- `d_model`：模型主隐藏维度
- `num_heads`：多头注意力的头数
- `num_queries`：每个序列域生成多少个 query token
- `num_hyformer_blocks`：堆多少层 HyFormer block
- `seq_encoder_type`：序列编码器用哪一种

### 第五类：loss 和优化器参数

例如：

- `loss_type`
- `focal_alpha`
- `focal_gamma`
- `sparse_lr`
- `sparse_weight_decay`

你要知道这个 baseline 有个推荐系统里很常见的设计：

- 稀疏参数和稠密参数分开优化

所以会同时出现：

- 普通学习率 `lr`
- 稀疏参数学习率 `sparse_lr`

### 第六类：NS token / Embedding 控制参数

例如：

- `emb_skip_threshold`
- `seq_id_threshold`
- `ns_groups_json`
- `ns_tokenizer_type`
- `user_ns_tokens`
- `item_ns_tokens`

这是这个 baseline 比标准 Transformer 更“推荐系统化”的地方。

如果你暂时读不懂，先记一句话：

这部分主要在控制“非序列离散特征怎么变成 NS token”。

## 5. `main()` 才是这份文件真正的骨架

下面按执行顺序拆解 `main()`。

---

### 第 1 步：拿到参数

```python
args = parse_args()
```

这里没什么魔法。

就是把前面收集好的配置拿过来。

---

### 第 2 步：检查关键路径

```python
missing = [...]
if missing:
    raise ValueError(...)
```

这一步的作用是防御式编程。

意思是：

如果下面这些路径没提供，就不要继续往下跑了：

- `data_dir`
- `ckpt_dir`
- `log_dir`

这是很实用的一步，因为不提前检查的话，后面很容易在更深层的地方报一个更难懂的错。

另外还有一行：

```python
if not args.tf_events_dir:
    args.tf_events_dir = os.path.join(args.log_dir, 'tb_events')
```

意思是：

如果你没单独给 TensorBoard 目录，就默认放到日志目录下面。

---

### 第 3 步：创建输出目录

```python
Path(args.ckpt_dir).mkdir(...)
Path(args.log_dir).mkdir(...)
Path(args.tf_events_dir).mkdir(...)
```

这是标准工程动作。

目的就是确保：

- checkpoint 目录存在
- 日志目录存在
- TensorBoard 目录存在

---

### 第 4 步：初始化日志和随机种子

```python
set_seed(args.seed)
create_logger(os.path.join(args.log_dir, 'train.log'))
logging.info(f"Args: {vars(args)}")
```

这里做了两件重要的事。

#### 4.1 固定随机种子

目的是让训练尽量可复现。

#### 4.2 创建日志系统

以后你在训练过程里看到的很多信息，都是从这里开始统一记录的。

如果训练出问题，通常第一件事就是回头看 `train.log`。

---

### 第 5 步：创建 TensorBoard writer

```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(args.tf_events_dir)
```

作用：

后面训练损失、验证指标可以写到 TensorBoard。

第一次阅读时，你只要知道：

这是“可视化训练曲线”的入口。

---

### 第 6 步：准备数据

这是 `main()` 里第一个真正重要的部分。

先看 schema 路径：

```python
if args.schema_path:
    schema_path = args.schema_path
else:
    schema_path = os.path.join(args.data_dir, 'schema.json')
```

意思是：

- 如果你手动传了 `schema_path`，就用它
- 否则默认认为 `schema.json` 放在数据目录里

然后会解析 `seq_max_lens`：

```python
seq_max_lens = {}
for pair in args.seq_max_lens.split(','):
    k, v = pair.split(':')
    seq_max_lens[k.strip()] = int(v.strip())
```

它把这样的字符串：

```text
seq_a:256,seq_b:256,seq_c:512,seq_d:512
```

变成一个 Python 字典。

最后调用：

```python
train_loader, valid_loader, pcvr_dataset = get_pcvr_data(...)
```

这是一个关键点。

它不只是返回 `train_loader` 和 `valid_loader`，还返回了 `pcvr_dataset`。

为什么？

因为后面建模型时，不仅需要 DataLoader，还需要从数据集对象里读到：

- 离散特征 schema
- dense 特征维度
- 各序列域 vocab 信息

也就是说，数据集对象本身还承担了“元信息提供者”的角色。

---

### 第 7 步：确定 NS groups

这一段是在决定：

非序列离散特征应该怎么分组。

如果 `ns_groups_json` 存在，就从 JSON 里读取：

```python
with open(args.ns_groups_json, 'r') as f:
    ns_groups_cfg = json.load(f)
```

然后做一件很关键的转换：

```python
user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(...)}
```

为什么要做这个？

因为 JSON 里存的是特征 id，也就是 `fid`。

但模型真正使用的是：

“这个特征在展平特征列表中的第几个位置”

所以这里其实在做一层映射：

- 从 `fid`
- 变成 `feature index`

如果没有这个 JSON，就退化成：

```python
user_ns_groups = [[i] for i in range(...)]
```

意思是：

每个特征单独成组。

这是一个很合理的默认行为，因为它保证了：

即使你没有准备好分组配置，模型也能正常跑起来。

---

### 第 8 步：把 dataset 元信息转成模型参数

这里先调用：

```python
user_int_feature_specs = build_feature_specs(...)
item_int_feature_specs = build_feature_specs(...)
```

这就是前面那个辅助函数真正发挥作用的地方。

然后代码把一大堆参数整理进 `model_args`：

```python
model_args = {...}
```

这一步非常值得你建立感觉：

`train.py` 并没有在调用模型构造函数时一项一项手写展开。

而是先把参数集中整理成一个字典，再：

```python
model = PCVRHyFormer(**model_args).to(args.device)
```

这是一种非常常见的工程写法。

优点是：

- 可读性更好
- 后面调试参数更方便
- 和配置系统更容易对接

---

### 第 9 步：记录模型规模信息

这里会打印：

- `num_ns`
- `T`
- `d_model`
- `rank_mixer_mode`
- 参数总量

特别是这行：

```python
T = args.num_queries * num_sequences + num_ns
```

这个 `T` 很重要。

因为在 `rank_mixer_mode='full'` 时，模型要求：

```text
d_model % T == 0
```

这不是训练技巧，而是结构约束。

你以后如果改了：

- `num_queries`
- NS token 数量
- 分组方式

结果模型报维度错误，第一时间就要想到是不是这里的约束没满足。

---

### 第 10 步：构建 EarlyStopping 和 trainer

这里先构建：

```python
early_stopping = EarlyStopping(...)
```

再构建：

```python
trainer = PCVRHyFormerRankingTrainer(...)
```

你第一次看的时候，只要知道 trainer 接管了这些职责：

- 训练循环
- 反向传播
- 验证
- early stop
- checkpoint

也就是说：

从这行开始：

```python
trainer.train()
```

`train.py` 基本就把控制权交出去了。

---

### 第 11 步：启动训练并收尾

最后就是：

```python
trainer.train()
writer.close()
logging.info("Training complete!")
```

这部分比较直观：

- 开始训练
- 关闭 TensorBoard writer
- 记录完成日志

## 6. 读 `train.py` 时你真正要抓住的 5 个变量

第一次不要试图记住所有参数名。

你只要抓住下面 5 个对象，整个文件就不会散。

### `args`

所有运行配置都在这里。

### `schema_path`

决定特征定义从哪里来。

### `train_loader / valid_loader / pcvr_dataset`

前两个是“训练时喂数据”的对象。

后一个是“提供元信息”的对象。

### `model`

真正的神经网络。

### `trainer`

真正执行训练循环的人。

## 7. 你第一次最容易卡住的 4 个点

### 卡点 1：为什么 dataset 要返回 3 个东西

因为不只是要喂 batch，还要把 schema 信息传给模型构造阶段。

### 卡点 2：为什么有 `ns_groups_json`

因为非序列离散特征不是直接扔给模型，而是要先组织成 NS token。

### 卡点 3：为什么参数这么多

因为这个 baseline 既控制训练，也控制模型结构，还控制推荐系统特有的 token 化方式。

### 卡点 4：为什么 trainer 和 model 分开

因为这是标准工程分层：

- `model.py` 只管前向结构
- `trainer.py` 只管训练逻辑
- `train.py` 只管组装

## 8. 对你最重要的阅读任务

你现在最适合做的不是继续往下翻更多文件，而是完成下面 3 个小任务。

### 任务 1：自己复述 `main()` 的流程

不看代码，自己说一遍：

1. 读参数
2. 检查路径
3. 建日志和随机种子
4. 建数据
5. 建 NS group
6. 建模型
7. 建 trainer
8. 开训

如果你能复述出来，说明你已经抓住了主流程。

### 任务 2：记住 `pcvr_dataset` 不是普通 dataset

它除了提供 batch，还保存了模型构建需要的 schema 元信息。

### 任务 3：记住 `train.py` 不做“核心算法”

核心算法不在这里。

这里做的是 orchestration，也就是“调度和组装”。

## 9. 看完这份文档之后，下一步该看哪里

最合理的下一步是：

1. 去看 `baseline/dataset.py`
2. 重点看 `_load_schema()` 和 `_convert_batch()`

因为你已经知道 `train.py` 会调用 `get_pcvr_data()` 了。

接下来最自然的问题就是：

“那数据到底是怎么变成模型输入张量的？”

这时再去看 `dataset.py`，你就不会迷路。

## 10. 一句话总结

`train.py` 的本质不是“实现模型”，而是：

把配置、数据、模型、训练器组装成一次完整训练任务的启动脚本。

如果你愿意，下一步我可以继续给你做第 2 篇：

`baseline/dataset.py` 中文精读。
