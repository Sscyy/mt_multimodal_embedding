#!/bin/bash
set -e  # 遇到错误立即退出

cd /home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain
source /home/sankuai/conda/bin/activate base

# 将项目根目录加到 PYTHONPATH，确保模块可以被正确导入
PROJECT_ROOT="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
TRAIN_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_100w/20260109/"
EVAL_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/test_10w/20260109/"

OUTPUT_DIR="./output/mrl_deepspeed"
LOG_DIR="./logs/mrl_deepspeed"

INCLUDE_GPUS="localhost:0,1,2,3"  

# 主节点配置 (单机多卡时使用默认值即可)
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29505}

# DeepSpeed 配置文件（使用绝对路径）
DS_CONFIG="${PROJECT_ROOT}/configs/ds_config.json"

# ============ NCCL 优化 ============
# export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN     # 调试时使用 INFO，正式训练用 WARN
export NCCL_TIMEOUT=1800

# ============ CUDA 优化 ============
export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# V100: 7.0 | A100: 8.0 | A10: 8.6 | H100: 9.0
# export TORCH_CUDA_ARCH_LIST="8.0"  # 取消注释并根据实际 GPU 修改


echo "启动 DeepSpeed 分布式训练 - MRL 对比学习"
echo "========================================================================"
echo "模型路径: ${MODEL_PATH}"
echo "训练数据: ${TRAIN_DATASET_PATH}"
echo "评测数据: ${EVAL_DATASET_PATH}"
echo "输出目录: ${OUTPUT_DIR}"
echo "日志目录: ${LOG_DIR}"
echo "GPU 配置: ${INCLUDE_GPUS}"
echo "DeepSpeed 配置: ${DS_CONFIG}"
echo "主节点: ${MASTER_ADDR}:${MASTER_PORT}"
echo "========================================================================"

# ============ 启动训练 (使用 DeepSpeed launcher) ============
deepspeed --include="${INCLUDE_GPUS}" \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    runners/run_mrl_deepspeed.py \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${TRAIN_DATASET_PATH}*.parquet" \
    --eval_dataset "${EVAL_DATASET_PATH}*.parquet" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --deepspeed_config "${DS_CONFIG}" \
    --num_epochs 1 \
    --train_batch_size 2 \
    --test_batch_size 200 \
    --num_workers_train 4 \
    --num_workers_test 4 \
    --learning_rate 2e-5 \
    --warmup_steps 100 \
    --mrl_nesting_dims 16 32 64 128 256 512 1024 \
    --temperature 0.07 \
    --log_interval 100 \
    --save_interval 500

echo ""
echo "========================================================================"
echo "训练完成!"
echo "模型保存: ${OUTPUT_DIR}"
echo "日志保存: ${LOG_DIR}"
echo "========================================================================"
