#!/bin/bash
set -e

export PATH=$PATH:/home/hadoop-ba-dealrank/.local/bin

SCRIPT_DIR=$(cd "$(dirname "$0")"; pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# HuggingFace 缓存路径（远端存储）
# export HF_HOME="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/cache"
# export HF_DATASETS_CACHE="${HF_HOME}/datasets"

pip3 install -r requirements.txt -i https://pip.sankuai.com/simple


export NCCL_IB_DISABLE=0  # 启用 InfiniBand
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=3600

# export NCCL_SOCKET_IFNAME=eth0

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


echo "开始infer"

LAUNCH_CMD=$(python3 "${PROJECT_ROOT}/hope_easy_job/hope_torch_distributed_launch.py")

$LAUNCH_CMD -m emb_infer.run_inference_qwen3vl_emb_with_image
