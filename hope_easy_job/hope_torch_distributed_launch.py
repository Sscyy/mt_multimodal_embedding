import json
import os
import sys

def get_launch_cmd():
    # 1. 判断是否在 AFO 集群环境中

    try:
        cluster_spec = json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"])
        afo_spec = json.loads(os.environ["AFO_SPEC"])
        
        role = cluster_spec["role"]
        # 确保只在 worker 节点生成命令，虽然通常脚本只在 worker 跑
        if role != "worker":
            # 如果是 ps 或其他角色，可能不需要启动 torchrun，或者逻辑不同
            # 这里简单处理，直接报错或返回空
            sys.stderr.write(f"Error: Role is {role}, expected 'worker'\n")
            sys.exit(1)

        node_rank = int(cluster_spec["index"])
        nnodes = len(cluster_spec[role])
        
        # 获取主节点信息
        master = afo_spec['cluster'][role][0]
        master_addr, master_ports = master.split(":")
        master_ports = master_ports.split(",")
        master_port = master_ports[0]
        
    except Exception as e:
        sys.stderr.write(f"Error parsing AFO env: {str(e)}\n")
        sys.exit(1)



    gpu_count = os.popen("nvidia-smi --list-gpus | wc -l").read().strip()
    nproc_per_node = int(gpu_count) if gpu_count else 1

    # 4. 构建 torchrun 命令
    # 注意：这里只构建前缀，后面的 -m runners... 由 shell 脚本拼接
    cmd = (
        "torchrun "
        "--nproc_per_node={} "
        "--nnodes={} "
        "--node_rank={} "
        "--master_addr={} "
        "--master_port={} "
        .format(
            nproc_per_node, nnodes, node_rank, master_addr, master_port
        )
    )
    
    return cmd

if __name__ == "__main__":
    # 只打印命令到 stdout，供 shell 脚本捕获
    print(get_launch_cmd())