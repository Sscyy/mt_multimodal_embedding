#!/bin/bash
set -e

export PATH=$PATH:/home/hadoop-ba-dealrank/.local/bin

SCRIPT_DIR=$(cd "$(dirname "$0")"; pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# HuggingFace 缓存路径（远端存储）
export HF_HOME="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"

# 配置参数
CHECKPOINT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain/output/mrl_distributed/checkpoint_0.1b_train_v1_epoch1_step9333"
BASE_MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
DATA='/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/deal_group_data/20260302/*.parquet'

pip3 install -r requirements.txt -i https://pip.sankuai.com/simple


export NCCL_IB_DISABLE=0  # 启用 InfiniBand
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=3600
# 建议增加网卡配置，防止走错网卡 (通常 eth0 或 bond0，视集群而定，不写通常也能自动识别)
# export NCCL_SOCKET_IFNAME=eth0

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DEVICE="cuda"

CACHE_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain/faiss_eval/eval_results"
LOG_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain/logs/inference"

LAUNCH_CMD=$(python3 "${PROJECT_ROOT}/hope_easy_job/hope_torch_distributed_launch.py")

$LAUNCH_CMD -m runners.run_inference \
    --checkpoint_path $CHECKPOINT_PATH \
    --base_model_path $BASE_MODEL_PATH \
    --data "$DATA" \
    --cache_dir $CACHE_DIR \
    --batch_size 128 \
    --num_workers 16 \
    --device $DEVICE \
    --log_dir $LOG_DIR \
    --mrl_dims 16 32 64 128 512


echo ""
echo "✓ 推理完成！Embeddings 已保存到: $CACHE_DIR"
echo ""

