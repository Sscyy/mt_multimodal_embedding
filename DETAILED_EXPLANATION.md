# 代码详细讲解 - 完整版

## 📖 目录

1. [整体流程](#整体流程)
2. [核心组件详解](#核心组件详解)
3. [数据流转过程](#数据流转过程)
4. [损失计算机制](#损失计算机制)
5. [训练过程详解](#训练过程详解)
6. [推理使用详解](#推理使用详解)

---

## 1. 整体流程

### 1.1 训练流程图

```
用户启动训练
    ↓
run.py: main()
    ↓
    ├─ 解析命令行参数 (param.py)
    │   └─ 包括是否启用 MRL、MRL 维度等
    ↓
    ├─ 加载模型 (load_model.py)
    │   ├─ 加载 Qwen3-VL 基座模型
    │   ├─ 添加 LoRA 适配器（微调）
    │   └─ 如果启用 MRL：包装 MRLWrapper
    │       ├─ 创建 MRLHead（投影层）
    │       └─ 组合 base_model + mrl_head
    ↓
    ├─ 准备数据 (loader.py)
    │   ├─ 读取 parquet 数据集
    │   ├─ 过滤有效图片
    │   └─ 创建 DataLoader
    ↓
    ├─ 配置优化器
    │   ├─ AdamW 优化器
    │   └─ 学习率调度器（带预热）
    ↓
    └─ 开始训练 (trainer.py)
        └─ MultiModalTrainer.train()
            ↓
            For each epoch:
                For each batch:
                    ├─ 前向传播
                    │   ├─ Qwen3-VL 处理图文
                    │   ├─ 提取隐藏状态
                    │   ├─ MRL Head 投影
                    │   └─ 计算 MRL 损失
                    ├─ 反向传播
                    ├─ 参数更新
                    ├─ 记录日志
                    └─ 保存检查点
```

### 1.2 为什么这样设计？

**问题 1**: 为什么要用 MRLWrapper 包装模型？

**答案**: 因为我们需要：
1. 获取模型的隐藏状态（不仅仅是最终的文本输出）
2. 同时计算两种损失：语言模型损失 + MRL 对比学习损失
3. 不改变原有模型结构，保持灵活性

**问题 2**: 为什么要分开 MRLHead 和 MRLWrapper？

**答案**: 职责分离，便于维护：
- `MRLHead`: 纯粹的 MRL 逻辑（投影 + 对比损失）
- `MRLWrapper`: 模型集成逻辑（提取隐藏状态 + 组合损失）

---

## 2. 核心组件详解

### 2.1 MRLHead - MRL 的核心大脑

```python
class MRLHead(nn.Module):
    def __init__(self, input_dim, nesting_dims=[64, 128, 256, 512, 1024], temperature=0.05):
        super().__init__()
        self.nesting_dims = sorted(nesting_dims)
        self.temperature = temperature
        self.max_dim = max(nesting_dims)
        self.projection = nn.Linear(input_dim, self.max_dim, bias=False)
        nn.init.orthogonal_(self.projection.weight)
```

**逐行解释**:

1. **`self.nesting_dims = sorted(nesting_dims)`**
   - 存储要训练的维度列表，并排序
   - 例如: [64, 128, 256, 512, 1024]
   - 为什么排序？因为我们要按照从小到大依次切片

2. **`self.temperature = 0.05`**
   - 对比学习的温度参数，控制相似度的"锐度"
   - 温度越小，模型对相似度的判断越严格
   - 类似于 softmax 的温度参数

3. **`self.max_dim = max(nesting_dims)`**
   - 找出最大维度（例如 1024）
   - 投影层输出这个最大维度，其他维度通过切片得到

4. **`self.projection = nn.Linear(input_dim, self.max_dim, bias=False)`**
   - 创建投影层：从模型隐藏维度 → 最大 MRL 维度
   - 例如: Linear(1024 → 1024) 或 Linear(2048 → 1024)
   - 为什么不加 bias？正交初始化更有效，bias 会破坏正交性

5. **`nn.init.orthogonal_(self.projection.weight)`**
   - 正交初始化权重矩阵
   - 保证不同维度之间相互独立，避免信息冗余
   - 这是 MRL 能工作的关键！

#### 前向传播逻辑

**关键点详解**:

#### Step 1: 为什么要处理输入形状？

Qwen3-VL 输出的隐藏状态是 3D 的：`[Batch, Seq_Len, Hidden_Dim]`，例如:
```
Batch=4, Seq_Len=100, Hidden_Dim=1024
→ [4, 100, 1024]
```

但我们需要每个样本一个向量，所以要池化：
```python
hidden_states.mean(dim=1)  # 在序列维度上求平均
→ [4, 1024]
```

这样每个样本（图文对）就有一个 1024 维的表示。

#### Step 2: 投影的作用？

投影层的作用是将模型的隐藏维度转换到 MRL 空间：

```
输入: [4, 1024] (Qwen3-VL 的隐藏维度可能是 1024/2048/4096)
     ↓ Linear(1024 → 1024)
输出: [4, 1024] (MRL 最大维度)
```

#### Step 3: 为什么需要 labels？

**In-Batch Negatives 策略**:

假设 batch_size=4，我们有 4 个样本：
```
样本 0: (图片0, 文本0)
样本 1: (图片1, 文本1)
样本 2: (图片2, 文本2)
样本 3: (图片3, 文本3)
```

labels = [0, 1, 2, 3] 的含义：
- 样本 0 应该和自己最相似（标签 0）
- 样本 1 应该和自己最相似（标签 1）
- ...

在对比学习中，我们期望：
- 对角线上的相似度高（正样本对）
- 非对角线的相似度低（负样本对）

#### Step 4: 对比学习损失的计算

让我们用一个具体例子：

```python
# 假设切片到 128 维
emb_slice = embeddings[:, :128]  # [4, 128]

# L2 归一化后
emb_slice = [
    [e00, e01, ..., e0_127],  # 样本 0 的 128 维向量（已归一化）
    [e10, e11, ..., e1_127],  # 样本 1
    [e20, e21, ..., e2_127],  # 样本 2
    [e30, e31, ..., e3_127],  # 样本 3
]

# 计算相似度矩阵（内积）
logits = emb_slice @ emb_slice.T / temperature

logits = [
    [sim(0,0), sim(0,1), sim(0,2), sim(0,3)],
    [sim(1,0), sim(1,1), sim(1,2), sim(1,3)],
    [sim(2,0), sim(2,1), sim(2,2), sim(2,3)],
    [sim(3,0), sim(3,1), sim(3,2), sim(3,3)],
]

# 我们希望对角线的值最大！
# labels = [0, 1, 2, 3] 告诉模型：
# - 第 0 行的最大值应该在第 0 列（自己和自己）
# - 第 1 行的最大值应该在第 1 列
# ...

# 使用交叉熵损失
loss = CrossEntropy(logits, labels)
```

**为什么要双向（i→j 和 j→i）？**

```python
loss_i2j = F.cross_entropy(logits, labels)      # 行方向
loss_j2i = F.cross_entropy(logits.T, labels)   # 列方向
```

双向对比确保对称性：
- i→j: 样本 i 的表示应该和自己最相似
- j→i: 被查询时，应该也和自己最相似

#### Step 5: 为什么要平均所有维度？

```python
total_loss = (loss_64 + loss_128 + loss_256 + loss_512 + loss_1024) / 5
```

每个维度的损失都同等重要，我们希望所有维度都能学好。

---

### 2.2 MRLWrapper - 模型集成器

```python
class MRLWrapper(nn.Module):
    def __init__(self, base_model, mrl_head, pooling_strategy='mean'):
        super().__init__()
        self.base_model = base_model      # Qwen3-VL + LoRA
        self.mrl_head = mrl_head          # MRLHead 实例
        self.pooling_strategy = pooling_strategy
```

**作用**: 把 Qwen3-VL 和 MRL 模块连接起来。

#### 提取隐藏状态

```python
def get_hidden_states(self, **inputs):
    # 让 Qwen3-VL 输出隐藏状态
    outputs = self.base_model(
        **inputs,
        output_hidden_states=True,  # 关键：要求输出隐藏状态
        return_dict=True
    )

    # 取最后一层
    last_hidden_state = outputs.hidden_states[-1]  # [Batch, Seq_Len, Hidden_Dim]

    # 池化成 [Batch, Hidden_Dim]
    if self.pooling_strategy == 'mean':
        # 考虑 attention_mask，只平均有效 token
        attention_mask = inputs.get('attention_mask', None)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = last_hidden_state.mean(dim=1)
    elif self.pooling_strategy == 'last':
        # 取最后一个有效 token
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_state.shape[0]
        pooled = last_hidden_state[torch.arange(batch_size), seq_lengths]

    return pooled
```

**为什么有两种池化策略？**

1. **mean (平均池化)**:
   - 考虑整个序列的信息
   - 适合大多数情况
   - 更稳定

2. **last (最后 token)**:
   - 只取最后一个位置
   - 适合因果语言模型（GPT 风格）
   - 计算更快

**为什么要考虑 attention_mask？**

举例说明：
```
样本 1: "这是一张图片" [PAD] [PAD] [PAD]
样本 2: "这是一张非常漂亮的风景图片"

attention_mask:
样本 1: [1, 1, 1, 1, 0, 0, 0]
样本 2: [1, 1, 1, 1, 1, 1, 1]
```

如果直接 mean，会把 PAD 的向量也算进去，导致不准确。
使用 mask 后，只平均有效的 token。

#### 前向传播：组合损失

```python
def forward(self, **inputs):
    # 1. 提取标签
    labels = inputs.pop('labels', None)

    # 2. 计算语言模型损失（如果有标签）
    lm_loss = None
    if labels is not None:
        outputs = self.base_model(**inputs, labels=labels, return_dict=True)
        lm_loss = outputs.loss

    # 3. 提取隐藏状态
    hidden_states = self.get_hidden_states(**inputs)

    # 4. 计算 MRL 损失
    mrl_loss, embeddings, mrl_loss_dict = self.mrl_head(hidden_states)

    # 5. 组合损失
    if lm_loss is not None:
        total_loss = lm_loss + mrl_loss
    else:
        total_loss = mrl_loss

    return {
        'loss': total_loss,
        'lm_loss': lm_loss,
        'mrl_loss': mrl_loss,
        'embeddings': embeddings,
        'loss_dict': {...}
    }
```

**为什么要同时计算两种损失？**

1. **lm_loss (语言模型损失)**:
   - 让模型学会生成正确的文本
   - 保持模型的语言理解能力

2. **mrl_loss (MRL 对比损失)**:
   - 让模型学会输出好的 embedding
   - 用于检索、匹配等任务

**组合训练的好处**:
```
total_loss = lm_loss + mrl_loss

这样模型同时学习：
1. 理解和生成文本（语言模型能力）
2. 输出好的向量表示（检索能力）
```

---

### 2.3 MultiModalTrainer - 训练引擎

```python
class MultiModalTrainer:
    def __init__(self, model, processor, train_dataloader, ...):
        self.model = model
        self.optimizer = optimizer
        self.scaler = torch.cuda.amp.GradScaler()  # 混合精度
        self.gradient_accumulation_steps = gradient_accumulation_steps
        ...
```

#### 训练循环核心逻辑

```python
def train_epoch(self):
    for step, batch in enumerate(self.train_dataloader):
        # 1. 前向传播
        if self.mixed_precision:
            with torch.cuda.amp.autocast():  # FP16
                outputs = self.model(**batch)
                loss = outputs['loss'] / self.gradient_accumulation_steps

        # 2. 反向传播
        if self.mixed_precision:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # 3. 梯度累积
        if (step + 1) % self.gradient_accumulation_steps == 0:
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            # 更新参数
            if self.mixed_precision:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()

            # 清空梯度
            self.optimizer.zero_grad()

            self.global_step += 1

        # 4. 日志和保存
        if self.global_step % self.log_interval == 0:
            self.log_metrics(outputs['loss_dict'])

        if self.global_step % self.save_interval == 0:
            self.save_checkpoint()
```

**关键技术点**:

#### 1. 混合精度训练

```python
with torch.cuda.amp.autocast():
    outputs = self.model(**batch)
```

**作用**:
- 自动将某些操作转为 FP16，节省显存
- 保持数值稳定性（关键操作仍用 FP32）
- 训练速度提升 20-30%

#### 2. 梯度累积

```python
loss = outputs['loss'] / self.gradient_accumulation_steps

if (step + 1) % self.gradient_accumulation_steps == 0:
    optimizer.step()
```

**为什么需要梯度累积？**

显存不足时，无法用大 batch size，但小 batch 训练不稳定。

解决方案：累积多个 mini-batch 的梯度再更新。

```
假设想要 batch_size=16，但显存只够 batch_size=4

设置:
  batch_size=4
  gradient_accumulation_steps=4

效果:
  每 4 个 mini-batch (4个样本) 累积梯度
  第 4 个 mini-batch 后更新参数
  → 等效于 batch_size=16
```

#### 3. 梯度裁剪

```python
torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm=1.0)
```

**为什么需要？**

防止梯度爆炸，限制梯度的最大范数。

```
如果某个参数的梯度突然变得很大（梯度爆炸）
→ 参数更新过大
→ 训练不稳定甚至崩溃

梯度裁剪：
  if ||grad|| > max_norm:
      grad = grad * (max_norm / ||grad||)
```

#### 4. 学习率调度

```python
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=100,
    num_training_steps=total_steps
)
```

**学习率变化曲线**:

```
Learning Rate
    ↑
    |     ╱‾‾‾‾‾‾‾‾‾╲
    |    ╱            ╲
    |   ╱              ╲
    |  ╱                ╲___________
    | ╱
    |╱
    +--------------------------------→ Steps
      ↑          ↑                  ↑
    Warmup     Peak             End
   (0-100)   (100-1000)      (1000+)
```

**为什么这样设计？**

1. **Warmup (预热)**:
   - 开始时学习率从 0 慢慢增加
   - 让模型稳定地适应数据
   - 避免一开始更新太大破坏预训练权重

2. **Linear Decay (线性衰减)**:
   - 训练后期逐渐降低学习率
   - 让模型收敛到更好的局部最优
   - 精细调整参数

---

### 2.4 参数配置系统

```python
# param.py
def parse_args():
    parser = argparse.ArgumentParser()

    # 基础参数
    parser.add_argument("--pretrain_model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)

    # MRL 参数
    parser.add_argument("--use_mrl", action="store_true")
    parser.add_argument("--mrl_nesting_dims", type=int, nargs='+',
                       default=[64, 128, 256, 512, 1024])
    parser.add_argument("--mrl_temperature", type=float, default=0.05)

    # 训练参数
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    ...
```

**设计思路**:

1. **灵活性**: 所有重要参数都可以通过命令行控制
2. **合理默认值**: 提供经过验证的默认配置
3. **分类清晰**: 基础参数、MRL 参数、训练参数分开

---

## 3. 数据流转过程

让我们跟踪一个完整的训练样本的流转：

### 输入数据

```python
# 原始数据 (parquet 文件)
{
    "item_id": "12345",
    "picture": "https://image.com/main.jpg",
    "other_pictures": ["https://image.com/sub1.jpg"],
    "title": "这是一个商品标题",
    "description": "商品描述信息",
    "brand_name": "品牌名",
    "cate_name": "类目名"
}
```

### Step 1: 数据加载 (loader.py)
...

### Step 2: 模型前向传播

#### 2.1 Qwen3-VL 处理

```python
# MRLWrapper.forward() 调用
outputs = self.base_model(**inputs, output_hidden_states=True)

# Qwen3-VL 内部处理:
# 1. Vision Encoder 处理图片
#    pixel_values [4, 3, 448, 448]
#    → vision_features [4, 256, 1024]
#
# 2. 将 vision_features 和 text_tokens 融合
#    → fused_features [4, 384, 1024]
#    (256 个 vision tokens + 128 个 text tokens)
#
# 3. Transformer 层处理
#    → hidden_states: List of [4, 384, 1024]
#       (每层一个，共 24 层假设)
```

#### 2.2 提取隐藏状态并池化

```python
# 取最后一层
last_hidden_state = outputs.hidden_states[-1]  # [4, 384, 1024]

# 平均池化（考虑 attention_mask）
pooled = masked_mean(last_hidden_state, attention_mask)  # [4, 1024]

# 现在每个样本有一个 1024 维的向量表示
pooled = [
    [h0_0, h0_1, ..., h0_1023],  # 样本 0
    [h1_0, h1_1, ..., h1_1023],  # 样本 1
    [h2_0, h2_1, ..., h2_1023],  # 样本 2
    [h3_0, h3_1, ..., h3_1023],  # 样本 3
]
```

#### 2.3 MRL 投影

```python
# MRLHead.forward()
embeddings = self.projection(pooled)  # [4, 1024] → [4, 1024]

# 经过正交初始化的线性变换
embeddings = [
    [e0_0, e0_1, ..., e0_1023],
    [e1_0, e1_1, ..., e1_1023],
    [e2_0, e2_1, ..., e2_1023],
    [e3_0, e3_1, ..., e3_1023],
]
```

#### 2.4 计算 MRL 损失

```python
for dim in [64, 128, 256, 512, 1024]:
    # 切片
    emb_d = embeddings[:, :dim]  # [4, dim]

    # 例如 dim=64:
    emb_64 = [
        [e0_0, e0_1, ..., e0_63],
        [e1_0, e1_1, ..., e1_63],
        [e2_0, e2_1, ..., e2_63],
        [e3_0, e3_1, ..., e3_63],
    ]

    # 归一化
    emb_64 = F.normalize(emb_64, p=2, dim=1)

    # 相似度矩阵
    sim = emb_64 @ emb_64.T / 0.05

    # sim = [
    #     [s00, s01, s02, s03],  # 样本 0 和所有样本的相似度
    #     [s10, s11, s12, s13],  # 样本 1 和所有样本的相似度
    #     [s20, s21, s22, s23],
    #     [s30, s31, s32, s33],
    # ]

    # 我们希望对角线最大（自己和自己最相似）
    labels = [0, 1, 2, 3]
    loss_64 = CrossEntropy(sim, labels)

    # 对所有维度重复...
    total_loss += loss_64

mrl_loss = total_loss / 5  # 平均
```

### Step 3: 反向传播

```python
# trainer.py
loss = outputs['loss']  # total_loss = lm_loss + mrl_loss
loss.backward()

# 梯度传播路径:
# loss → mrl_loss → embeddings → projection.weight → pooled →
# last_hidden_state → Qwen3-VL layers → LoRA weights

# LoRA 的优势：只更新少量参数
# 原始 Qwen3-VL 参数: frozen (不更新)
# LoRA 适配器: 更新 (~10M 参数)
# MRL projection: 更新 (~1M 参数)
```

### Step 4: 参数更新

```python
# 梯度累积 4 步后
if step % 4 == 0:
    optimizer.step()  # 使用 AdamW 更新参数
    scheduler.step()  # 更新学习率
    optimizer.zero_grad()  # 清空梯度
```

### Step 5: 日志记录

```python
log_data = {
    'global_step': 100,
    'epoch': 0,
    'lr': 1.8e-05,
    'total_loss': 2.345,
    'lm_loss': 1.234,
    'mrl_loss': 1.111,
    'mrl_loss_dim_64': 1.2,
    'mrl_loss_dim_128': 1.15,
    'mrl_loss_dim_256': 1.1,
    'mrl_loss_dim_512': 1.05,
    'mrl_loss_dim_1024': 1.0
}

# 写入 jsonl 文件
with open(log_file, 'a') as f:
    f.write(json.dumps(log_data) + '\n')
```

---

## 4. 损失计算机制详解

### 4.1 语言模型损失 (lm_loss)

```python
# Qwen3-VL 的标准交叉熵损失
# 目标：预测下一个 token

# 输入序列: "这是一张[图片]风景照片"
# 模型预测:
#   给定 "这是一张[图片]" → 预测 "风"
#   给定 "这是一张[图片]风" → 预测 "景"
#   ...

lm_loss = CrossEntropy(logits, labels)
```

**作用**: 保持模型的语言理解和生成能力。

### 4.2 MRL 对比损失 (mrl_loss)

#### 直观理解

```
目标：让同一个样本在不同维度下，都和自己最相似

假设 batch 有 4 个样本：
  样本 0: (猫的图片, "一只可爱的猫")
  样本 1: (狗的图片, "一只忠诚的狗")
  样本 2: (花的图片, "一朵美丽的花")
  样本 3: (车的图片, "一辆红色的车")

在 64 维空间:
  样本 0 的 64 维向量应该:
    - 和样本 0 自己最相似（高相似度）
    - 和样本 1/2/3 不相似（低相似度）

在 128 维空间:
  样本 0 的 128 维向量应该:
    - 和样本 0 自己最相似
    - 和样本 1/2/3 不相似

...对所有维度都这样训练
```

#### 数学形式

```python
# 对于维度 d
emb_d = embeddings[:, :d]  # [B, d]
emb_d = F.normalize(emb_d)  # L2 归一化

# 相似度矩阵
S = emb_d @ emb_d.T / τ  # [B, B]

# S[i,j] = cos_similarity(emb_i, emb_j) / τ
# 其中 τ (temperature) 控制分布的"尖锐程度"

# 对比损失（希望对角线概率最大）
loss_d = -log(exp(S[i,i]) / Σ_j exp(S[i,j]))

# 这就是 InfoNCE 损失！
# 等价于 CrossEntropy(S[i], label=i)
```

#### 温度参数的作用

```python
temperature = 0.05  # 默认值

# 例子：两个向量的余弦相似度 = 0.8

# 如果 temperature = 0.05:
#   scaled_sim = 0.8 / 0.05 = 16
#   softmax(16) → 非常大的概率（接近 1）

# 如果 temperature = 0.5:
#   scaled_sim = 0.8 / 0.5 = 1.6
#   softmax(1.6) → 中等概率

# 温度越小 → 对相似度的要求越严格
```

### 4.3 总损失

```python
total_loss = lm_loss + mrl_loss

# 例如:
lm_loss = 1.234
mrl_loss = (1.2 + 1.15 + 1.1 + 1.05 + 1.0) / 5 = 1.1

total_loss = 1.234 + 1.1 = 2.334
```

**为什么直接相加？**

两种损失的量级相近（都在 0-5 之间），直接相加平衡性较好。

如果需要调整权重：
```python
total_loss = λ1 * lm_loss + λ2 * mrl_loss
```

---

## 5. 训练过程详解

### 5.1 完整训练流程

```python
# 伪代码形式

# === 初始化阶段 ===
model = load_model_with_mrl(args)
dataloader = create_dataloader(args)
optimizer = AdamW(model.parameters(), lr=2e-5)
scheduler = get_linear_schedule_with_warmup(...)

# === 训练循环 ===
for epoch in range(num_epochs):
    for step, batch in enumerate(dataloader):
        # 1. 前向传播
        outputs = model(**batch)
        loss = outputs['loss'] / gradient_accumulation_steps

        # 2. 反向传播
        loss.backward()

        # 3. 梯度累积
        if (step + 1) % gradient_accumulation_steps == 0:
            # 3.1 梯度裁剪
            clip_grad_norm_(model.parameters(), max_norm=1.0)

            # 3.2 参数更新
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            global_step += 1

            # 3.3 日志记录
            if global_step % log_interval == 0:
                log_metrics(outputs['loss_dict'])

            # 3.4 保存检查点
            if global_step % save_interval == 0:
                save_checkpoint(model, optimizer, global_step)

    # === Epoch 结束 ===
    save_checkpoint(model, optimizer, epoch, epoch_end=True)

# === 训练完成 ===
print("Training finished!")
```

### 5.2 关键训练技巧

#### 1. 梯度累积模拟大 Batch

```python
# 目标: 等效 batch_size = 16
# 实际: batch_size = 4, accumulation_steps = 4

# Mini-batch 1:
loss1 = forward(batch1) / 4  # 除以累积步数
loss1.backward()  # 累积梯度

# Mini-batch 2:
loss2 = forward(batch2) / 4
loss2.backward()  # 继续累积

# Mini-batch 3:
loss3 = forward(batch3) / 4
loss3.backward()

# Mini-batch 4:
loss4 = forward(batch4) / 4
loss4.backward()

# 现在梯度 = (grad1 + grad2 + grad3 + grad4) / 4
optimizer.step()  # 更新参数
optimizer.zero_grad()  # 清空梯度
```

#### 2. 混合精度加速

```python
# 自动混合精度
with torch.cuda.amp.autocast():
    outputs = model(**batch)
    loss = outputs['loss']

# scaler 处理数值稳定性
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**效果**:
- FP16 计算: 2倍速度提升
- 显存节省: 30-50%
- 精度损失: 几乎没有（关键操作仍用 FP32）

#### 3. 学习率预热

```python
# 前 100 步: 学习率从 0 线性增加到 2e-5
# 之后: 线性衰减到 0

# 为什么需要？
# 防止训练初期大的学习率破坏预训练权重
```

---

## 6. 推理使用详解

### 6.1 加载训练好的模型

```python
from model.load_model import load_qwen_vl_model_with_mrl
from peft import PeftModel
import torch

# 1. 设置参数
class Args:
    pretrain_model_path = "/path/to/qwen3-vl"
    use_mrl = True
    mrl_nesting_dims = [64, 128, 256, 512, 1024]
    mrl_temperature = 0.05
    mrl_pooling_strategy = "mean"

args = Args()

# 2. 加载基础模型结构
model, processor = load_qwen_vl_model_with_mrl(args)

# 3. 加载训练的权重
checkpoint_dir = "output/checkpoint-step-10000"

# 3.1 加载 LoRA 权重
model.base_model = PeftModel.from_pretrained(
    model.base_model.base_model,
    checkpoint_dir
)

# 3.2 加载 MRL Head 权重
model.mrl_head.load_state_dict(
    torch.load(f"{checkpoint_dir}/mrl_head.pt")
)

model.eval()
```

### 6.2 单个样本推理

```python
from PIL import Image

# 准备输入
image = Image.open("product.jpg")
text = "这是一个商品标题"

# 处理
inputs = processor(
    text=[text],
    images=[image],
    return_tensors="pt"
)

# 推理
with torch.no_grad():
    outputs = model(**inputs)
    embeddings = outputs['embeddings']  # [1, 1024]

# 使用不同维度
emb_64 = embeddings[0, :64].cpu().numpy()    # 快速检索
emb_256 = embeddings[0, :256].cpu().numpy()  # 平衡
emb_1024 = embeddings[0, :1024].cpu().numpy()  # 高精度
```

### 6.3 批量提取特征

```python
def extract_batch_features(images, texts, model, processor, dim=256):
    """批量提取特征"""
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs['embeddings'][:, :dim]

    return embeddings.cpu().numpy()

# 使用
images = [Image.open(f"img_{i}.jpg") for i in range(100)]
texts = [f"商品 {i}" for i in range(100)]

features = extract_batch_features(images, texts, model, processor, dim=256)
# features.shape = (100, 256)
```

### 6.4 检索应用

```python
import faiss
import numpy as np

# 1. 构建索引（离线）
def build_index(image_paths, texts, model, processor):
    # 提取所有商品的特征（64维，快速检索）
    all_features = []
    for i in range(0, len(image_paths), 32):  # 批量处理
        batch_images = [Image.open(p) for p in image_paths[i:i+32]]
        batch_texts = texts[i:i+32]
        features = extract_batch_features(
            batch_images, batch_texts, model, processor, dim=64
        )
        all_features.append(features)

    all_features = np.vstack(all_features)  # [N, 64]

    # 构建 FAISS 索引
    index = faiss.IndexFlatIP(64)  # 内积检索
    faiss.normalize_L2(all_features)  # L2 归一化
    index.add(all_features)

    return index, all_features

# 2. 查询（在线）
def search(query_image, query_text, index, model, processor, top_k=100):
    # 2.1 快速初筛（64维）
    query_feature_64 = extract_batch_features(
        [query_image], [query_text], model, processor, dim=64
    )
    faiss.normalize_L2(query_feature_64)

    distances, indices = index.search(query_feature_64, top_k)
    # 得到 top 100 候选

    # 2.2 精细排序（1024维）
    candidate_images = [all_images[idx] for idx in indices[0]]
    candidate_texts = [all_texts[idx] for idx in indices[0]]

    query_feature_1024 = extract_batch_features(
        [query_image], [query_text], model, processor, dim=1024
    )

    candidate_features_1024 = extract_batch_features(
        candidate_images, candidate_texts, model, processor, dim=1024
    )

    # 计算相似度
    similarities = np.dot(candidate_features_1024, query_feature_1024.T).flatten()

    # 重新排序
    sorted_indices = np.argsort(-similarities)  # 降序
    final_indices = indices[0][sorted_indices[:10]]  # top 10

    return final_indices

# 使用
query_img = Image.open("query.jpg")
query_txt = "红色连衣裙"
results = search(query_img, query_txt, index, model, processor)
```

**两阶段检索的优势**:

```
第一阶段（64维）:
  - 从 1,000,000 个商品中筛选出 100 个
  - 速度快（64维向量比较）

第二阶段（1024维）:
  - 对 100 个候选精细排序
  - 精度高（1024维向量比较）

总时间 << 直接用1024维检索1,000,000个商品
```

---

## 7. 总结

### 核心思想

**MRL 就像俄罗斯套娃**：
```
┌─────────────────────── 1024 维 ───────────────────────┐
│ ┌──────────────────── 512 维 ────────────────────┐   │
│ │ ┌────────────────── 256 维 ──────────────────┐ │   │
│ │ │ ┌──────────────── 128 维 ────────────────┐ │ │   │
│ │ │ │ ┌──────────── 64 维 ──────────────┐   │ │ │   │
│ │ │ │ │                                 │   │ │ │   │
│ │ │ │ │   核心语义信息（最重要的64维）   │   │ │ │   │
│ │ │ │ │                                 │   │ │ │   │
│ │ │ │ └─────────────────────────────────┘   │ │ │   │
│ │ │ │        + 更多细节（64维）             │ │ │   │
│ │ │ └───────────────────────────────────────┘ │ │   │
│ │ │              + 更多细节（128维）           │ │   │
│ │ └─────────────────────────────────────────────┘ │   │
│ │                  + 更多细节（256维）             │   │
│ └───────────────────────────────────────────────────┘   │
│                      + 更多细节（512维）                 │
└─────────────────────────────────────────────────────────┘
```

### 代码架构

```
用户
  ↓ 执行 bash script/train_with_mrl.sh
run.py
  ↓ 调用
load_model.py (加载 Qwen3-VL + LoRA + MRL)
  ↓ 返回 MRLWrapper
trainer.py (训练循环)
  ↓ 每个 batch
MRLWrapper.forward()
  ├→ Qwen3-VL (处理图文)
  │   ↓ 输出隐藏状态
  ├→ get_hidden_states() (提取并池化)
  │   ↓ 输出 [Batch, Hidden_Dim]
  └→ MRLHead.forward() (计算 MRL 损失)
      ├→ projection (投影到最大维度)
      └→ 对每个维度计算对比损失
          ↓ 返回 mrl_loss
组合 lm_loss + mrl_loss
  ↓ 反向传播
更新 LoRA 权重 + MRL Head 权重
  ↓ 重复直到收敛
保存检查点
```