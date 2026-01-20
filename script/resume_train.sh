#!/bin/bash

# 使用方法: bash script/resume_train.sh <checkpoint_dir>
# 例子: bash script/resume_train.sh ./output/mrl_distributed/checkpoint_epoch1_step1000

set -e

if [ $# -eq 0 ]; then
    echo "❌ 错误：未指定检查点目录"
    echo ""
    echo "📖 使用方法:"
    echo "  bash script/resume_train.sh <checkpoint_dir>"
    echo ""
    echo "📂 例子:"
    echo "  bash script/resume_train.sh ./output/mrl_distributed/checkpoint_epoch1_step500"
    echo ""
    echo "📋 可用的检查点列表:"
    ls -lah ./output/mrl_distributed/ 2>/dev/null | grep checkpoint_ || echo "   (未找到检查点)"
    exit 1
fi

CHECKPOINT_DIR="$1"

# 检查检查点是否存在
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "❌ 检查点目录不存在: $CHECKPOINT_DIR"
    exit 1
fi

# 检查是否包含必要的文件
if [ ! -f "$CHECKPOINT_DIR/training_state.pt" ]; then
    echo "⚠️  警告: 未找到 training_state.pt，将仅加载模型权重"
fi

cd /home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain
source /home/sankuai/conda/bin/activate vllm

MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
TRAIN_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_100w/20260109/"
EVAL_DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/test_10w/20260109/"

OUTPUT_DIR="./output/mrl_distributed"
LOG_DIR="./logs/mrl_distributed"

# 设置可见 GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# GPU 数量
NUM_GPUS=8

# 主节点配置
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29505}

export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=3600  # 增加到 60 分钟

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                     🔄 断点续训 - 恢复训练                             ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

# 获取检查点中的 epoch 和 step 信息
if [ -f "$CHECKPOINT_DIR/training_state.pt" ]; then
    echo "✅ 将从该检查点恢复训练状态"
    echo "   (包括: epoch, global_step, 优化器状态, 学习率调度器)"
else
    echo "⚠️  检查点缺少 training_state.pt，仅加载模型权重"
fi

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                         开始恢复训练                                  ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""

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
    --resume_from_checkpoint "${CHECKPOINT_DIR}" \
    --num_epochs 1 \
    --train_batch_size 16 \
    --test_batch_size 120 \
    --num_workers_train 10 \
    --num_workers_test 10 \
    --learning_rate 4e-5 \
    --warmup_steps 150 \
    --mrl_nesting_dims 16 32 64 128 256 512 1024 2048 \
    --temperature 0.07 \
    --log_interval 100 \
    --save_interval 500 \
    --mixed_precision \
    --use_gradient_checkpointing

echo ""
echo "╔════════════════════════════════════════════════════════════════════════╗"
echo "║                       🎉 恢复训练完成！                                ║"
echo "╚════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "📂 输出位置:"
echo "  模型保存: ${OUTPUT_DIR}"
echo "  日志保存: ${LOG_DIR}"
echo ""
