#!/bin/bash
set -e  # 遇到错误立即退出

cd /home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain
source /home/sankuai/conda/bin/activate vllm

MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
TRAIN_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_100w/20260109/"
EVAL_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/test_10w/20260109/"

OUTPUT_DIR="./output/mrl_distributed"
LOG_DIR="./logs/mrl_distributed"

# 设置可见 GPU (根据实际情况修改)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# GPU 数量
NUM_GPUS=8

# 主节点配置 (单机多卡时使用默认值即可)
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29505}

# export NCCL_SOCKET_NTHREADS=4
# export NCCL_NSOCKS_PERTHREAD=8

export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN     # 调试时使用 INFO，正式训练用 WARN
export NCCL_TIMEOUT=3600   

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


echo "启动分布式训练 - MRL 对比学习"
echo "========================================================================"
echo "模型路径: ${MODEL_PATH}"
echo "训练数据: ${TRAIN_DATASET_PATH}"
echo "评测数据: ${EVAL_DATASET_PATH}"
echo "输出目录: ${OUTPUT_DIR}"
echo "日志目录: ${LOG_DIR}"
echo "GPU 数量: ${NUM_GPUS}"
echo "主节点: ${MASTER_ADDR}:${MASTER_PORT}"
echo "========================================================================"

# ============ 启动训练 ============
torchrun \
    --nproc_per_node=${NUM_GPUS} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    -m runners.run_mrl_distributed \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${TRAIN_DATASET_PATH}*.parquet" \
    --eval_dataset "${EVAL_DATASET_PATH}*.parquet" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --num_epochs 2 \
    --train_batch_size 16 \
    --test_batch_size 180 \
    --num_workers_train 12 \
    --num_workers_test 10 \
    --learning_rate 2e-5 \
    --warmup_steps 150 \
    --gradient_accumulation_steps 3 \
    --mrl_nesting_dims 16 32 64 128 256 512 1024 2048 \
    --temperature 0.1 \
    --log_interval 100 \
    --save_interval 500 \
    --mixed_precision \
    --use_gradient_checkpointing 

echo ""
echo "========================================================================"
echo "训练over!"
echo "模型保存: ${OUTPUT_DIR}"
echo "日志保存: ${LOG_DIR}"
echo "========================================================================"
