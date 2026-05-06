#!/bin/bash
set -e  # 遇到错误立即退出

set -o pipefail

export PATH=$PATH:/home/hadoop-ba-dealrank/.local/bin

SCRIPT_DIR=$(cd "$(dirname "$0")"; pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# HuggingFace 缓存路径（远端存储）
export HF_HOME="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_MODULES_CACHE="${HF_HOME}/modules"


MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"

TRAIN_DATASET_PATH='/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample_v2/'

OUTPUT_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain/output/mrl_distributed"
LOG_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain/logs/mrl_distributed_v2"

pip3 install -r requirements.txt -i https://pip.sankuai.com/simple

# --- 分布式环境配置 (核心修改) ---

export NCCL_IB_DISABLE=0  # 启用 InfiniBand
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=3600

# export NCCL_SOCKET_IFNAME=eth0

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


LAUNCH_CMD=$(python3 "${PROJECT_ROOT}/hope_easy_job/hope_torch_distributed_launch.py")

echo "启动分布式训练 - MRL 对比学习"
echo "========================================================================"
echo "生成启动命令: ${LAUNCH_CMD}"
echo "模型路径: ${MODEL_PATH}"
echo "log路径: ${LOG_DIR}"
echo "output路径: ${OUTPUT_DIR}"
echo "========================================================================"


$LAUNCH_CMD -m runners.run_mrl_distributed \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${TRAIN_DATASET_PATH}*.parquet" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --num_epochs 1 \
    --train_batch_size 32 \
    --gc_num_steps 4 \
    --num_workers_train 16 \
    --learning_rate 1e-4 \
    --warmup_steps 3000 \
    --mrl_nesting_dims 16 32 64 128 512 2048 \
    --temperature 0.09 \
    --ntp_loss_weight 0.2 \
    --log_interval 100 \
    --mixed_precision \
    --use_gradient_checkpointing

echo "========================================================================"
echo "训练结束"