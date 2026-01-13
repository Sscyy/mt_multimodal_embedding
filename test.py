import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    # 1. 基础环境获取
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # 2. 只有这一句打印，确认进程起来了
    print(f"[Rank {rank}] 进程启动，准备设置设备...")
    torch.cuda.set_device(local_rank)
    
    # 3. 初始化通信
    print(f"[Rank {rank}] 正在初始化 NCCL...")
    dist.init_process_group(backend="nccl")
    print(f"[Rank {rank}] NCCL 初始化完成！")

    # 4. 造一个超级小的模型
    model = nn.Linear(10, 10).to(local_rank)
    
    # 5. 测试 DDP 包装 (如果你这里卡住，说明是环境网络问题)
    print(f"[Rank {rank}] 正在进行 DDP 包装...")
    model = DDP(model, device_ids=[local_rank])
    print(f"[Rank {rank}] DDP 包装成功！")

    # 6. 测试一次广播 (AllReduce)
    print(f"[Rank {rank}] 正在测试 Tensor 通信...")
    tensor = torch.ones(1).to(local_rank)
    dist.all_reduce(tensor)
    print(f"[Rank {rank}] 通信成功！结果: {tensor.item()}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()