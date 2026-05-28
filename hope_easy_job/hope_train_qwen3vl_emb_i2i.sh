#!/bin/bash
set -e
set -o pipefail

export PATH=$PATH:/home/hadoop-ba-dealrank/.local/bin

SCRIPT_DIR=$(cd "$(dirname "$0")"; pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

export HF_HOME="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_MODULES_CACHE="${HF_HOME}/modules"

MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-Embedding-2B"

TRAIN_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/I2I_data/"

OUTPUT_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/Tokenizer/mt_mllm_pretrain/output/qwen3vl_emb_i2i"
LOG_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/Tokenizer/mt_mllm_pretrain/logs/qwen3vl_emb_i2i"

pip3 install -r requirements.txt -i https://pip.sankuai.com/simple

export NCCL_IB_DISABLE=0
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=3600

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LAUNCH_CMD=$(python3 "${PROJECT_ROOT}/hope_easy_job/hope_torch_distributed_launch.py")

echo "启动分布式训练 - Qwen3-VL-Embedding I2I 对比学习"
echo "========================================================================"
echo "生成启动命令: ${LAUNCH_CMD}"
echo "模型路径: ${MODEL_PATH}"
echo "数据路径: ${TRAIN_DATASET_PATH}"
echo "log路径: ${LOG_DIR}"
echo "output路径: ${OUTPUT_DIR}"
echo "========================================================================"

$LAUNCH_CMD -m runners.run_qwen3vl_emb_i2i \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${TRAIN_DATASET_PATH}*.parquet" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --num_epochs 1 \
    --train_batch_size 128 \
    --gc_num_steps 4 \
    --num_workers 12 \
    --learning_rate 2e-5 \
    --warmup_steps 100 \
    --mrl_nesting_dims 32 64 128 256 512 2048 \
    --temperature 0.07 \
    --log_interval 100 \
    --save_steps 1000 \
    --mixed_precision \
    --use_gradient_checkpointing
    # 断点续训时取消注释并填写 checkpoint 路径：
    # --resume_from_checkpoint "${OUTPUT_DIR}/checkpoint_epoch1_step5000"

echo "========================================================================"
echo "训练结束"
