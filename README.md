## 📝 架构建议

新增配置层：
├── config/
│   ├── base_config.yaml
│   ├── contrastive_config.yaml
│   └── mrl_config.yaml

新增日志层：
├── utils/
│   ├── logger.py
│   └── metrics.py

改进数据层：
├── dataset_func/
│   ├── base_dataset.py
│   ├── contrastive_dataset.py
│   └── mrl_dataset.py

#### 实时监控日志

```bash
# 监控损失变化
tail -f logs/train_log_*.jsonl | jq '{step: .global_step, loss: .total_loss, mrl: .mrl_loss}'
```

#### 分析训练日志

```python
import json
import matplotlib.pyplot as plt

# 读取日志
logs = []
with open('logs/train_log_20260104_123456.jsonl') as f:
    for line in f:
        logs.append(json.loads(line))

# 提取数据
steps = [log['global_step'] for log in logs]
total_loss = [log['total_loss'] for log in logs]
mrl_loss = [log['mrl_loss'] for log in logs]

# 绘图
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(steps, total_loss)
plt.xlabel('Step')
plt.ylabel('Total Loss')
plt.title('Training Loss')

plt.subplot(1, 2, 2)
plt.plot(steps, mrl_loss)
plt.xlabel('Step')
plt.ylabel('MRL Loss')
plt.title('MRL Loss')

plt.tight_layout()
plt.savefig('training_curves.png')
```

#### 查看各维度损失

```python
# 分析各维度的损失
dims = [64, 128, 256, 512, 1024]
dim_losses = {dim: [] for dim in dims}

for log in logs:
    for dim in dims:
        key = f'mrl_loss_dim_{dim}'
        if key in log:
            dim_losses[dim].append(log[key])

# 绘制各维度损失
plt.figure(figsize=(10, 6))
for dim in dims:
    plt.plot(dim_losses[dim], label=f'{dim}D')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Loss by Embedding Dimension')
plt.legend()
plt.savefig('dimension_losses.png')
```


### 常见问题解决

#### 问题 1: CUDA Out of Memory

```bash
# 解决方法：减小 batch size，增加梯度累积
--batch_size 2 \
--gradient_accumulation_steps 8
```

#### 问题 2: 训练速度慢

```bash
# 解决方法：
# 1. 启用混合精度
--mixed_precision

# 2. 增加 num_workers
--num_workers 4

# 3. 减小图片分辨率（修改 processor 配置）
```

#### 问题 3: 损失不下降

```bash
# 解决方法：
# 1. 降低学习率
--learning_rate 5e-6

# 2. 增加预热步数
--warmup_steps 500

# 3. 检查数据质量
```

### 8. 性能优化建议

#### GPU 优化

```python
# 启用 TF32（Ampere 架构及以上）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 使用 channels_last 内存格式
model = model.to(memory_format=torch.channels_last)
```

#### 数据加载优化

```python
# 使用更多的 workers
dataloader = DataLoader(
    dataset,
    batch_size=4,
    num_workers=4,
    pin_memory=True,
    prefetch_factor=2
)
```

#### 混合精度优化

```python
# 使用 bfloat16（如果硬件支持）
model = model.to(torch.bfloat16)

# 或在训练器中配置
scaler = torch.cuda.amp.GradScaler()
```
