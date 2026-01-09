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

### 常见问题解决

#### 问题 1: CUDA Out of Memory

# 解决方法：减小 batch size，增加梯度累积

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

###  性能优化建议

#### GPU 优化

```python
# 启用 TF32（Ampere 架构及以上）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 使用 channels_last 内存格式
model = model.to(memory_format=torch.channels_last)
```

#### 数据加载优化

# 使用更多的 workers


#### 混合精度优化

