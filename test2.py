# ddp_minimal_example.py

import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn as nn
import torch.optim as optim
def main():
    # 1. 获取当前进程的local_rank, world_size等
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])

    # 2. 初始化分布式环境
    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)

    # 3. 构建模型并移动到对应GPU
    model = nn.Linear(10, 5).cuda(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    devices = set(param.device for param in model.parameters())
    num_params = sum(p.numel() for p in model.parameters())
    size_params = len(list(model.parameters()))
    print(f"霍士杰 应用 DDP 包装 {world_size} {local_rank} {devices} {num_params} {size_params}")

    # 4. 构建优化器
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # 5. 伪造数据，每个进程用同一数据
    for epoch in range(3):
        inputs = torch.randn(16, 10).cuda(local_rank)
        targets = torch.randn(16, 5).cuda(local_rank)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.functional.mse_loss(outputs, targets)
        loss.backward()
        optimizer.step()

        print(f"Rank {rank} Epoch {epoch} Loss {loss.item()}")

    # 6. 结束时清理分布式环境
    dist.destroy_process_group()


if __name__ == '__main__':
    main()