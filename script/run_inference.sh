#!/bin/bash
set -e

# 配置参数
CHECKPOINT_PATH="./output/mrl_distributed/checkpoint_epoch2_step13746"
BASE_MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
DATA="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/test_10w/20260109/*.parquet"

PROJECT_ROOT="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

MAX_SAMPLES=20000
SKIP_BATCHES=750
BATCH_SIZE=20
NUM_WORKERS=10
DEVICE="cuda"
MRL_DIM=64
FORCE_CPU=false

CACHE_DIR="./faiss_eval/embeddings_cache"
LOG_DIR="./logs/inference"

# 检测 GPU
NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")

if [ "$NUM_GPUS" -eq 0 ]; then
    if [ "$FORCE_CPU" != true ]; then
        echo "Error: No GPU found. Set FORCE_CPU=true to use CPU."
        exit 1
    fi
    python runners/run_inference.py \
        --checkpoint_path $CHECKPOINT_PATH \
        --base_model_path $BASE_MODEL_PATH \
        --data "$DATA" \
        --cache_dir $CACHE_DIR \
        --max_samples $MAX_SAMPLES \
        --skip_batches $SKIP_BATCHES \
        --batch_size $BATCH_SIZE \
        --num_workers $NUM_WORKERS \
        --device cpu \
        --log_dir $LOG_DIR \
        ${MRL_DIM:+--mrl_dim $MRL_DIM}
else
    torchrun --nproc_per_node=$NUM_GPUS \
        runners/run_inference.py \
        --checkpoint_path $CHECKPOINT_PATH \
        --base_model_path $BASE_MODEL_PATH \
        --data "$DATA" \
        --cache_dir $CACHE_DIR \
        --max_samples $MAX_SAMPLES \
        --skip_batches $SKIP_BATCHES \
        --batch_size $BATCH_SIZE \
        --num_workers $NUM_WORKERS \
        --device $DEVICE \
        --log_dir $LOG_DIR \
        ${MRL_DIM:+--mrl_dim $MRL_DIM}
fi

echo ""
echo "✓ 推理完成！Embeddings 已保存到: $CACHE_DIR"
echo ""

