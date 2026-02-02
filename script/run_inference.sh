#!/bin/bash
# 推理脚本：提取 embeddings

# 配置参数
CHECKPOINT_PATH="./output/mrl_distributed/checkpoint_v3_epoch1_step7278"
BASE_MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
DATA="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/test_10w/20260109/*.parquet"

PROJECT_ROOT="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# 推理配置
MAX_SAMPLES=20000      # 最大样本数
SKIP_BATCHES=750       # 15000/batch size
BATCH_SIZE=20          # batch size
NUM_WORKERS=10         # dataloader num_workers
DEVICE="cuda"          # 推理设备（cuda/cpu）
MRL_DIM=64             # MRL 维度（None 表示完整维度，64/128/256 等表示截断维度）

# 缓存配置
CACHE_DIR="./faiss_eval/embeddings_cache/v3"  # Embedding 缓存目录

# 日志配置
LOG_DIR="./logs/inference"

echo "=========================================="
echo "推理 - 提取 embeddings"
echo "  MRL 维度: ${MRL_DIM:-完整维度}"
echo "=========================================="

python runners/run_inference.py \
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

# 检查推理是否成功
if [ ! -d "$CACHE_DIR" ] || [ ! -f "$CACHE_DIR/meta_info.json" ]; then
    echo "❌ 推理失败，未找到缓存目录或元信息"
    exit 1
fi

echo ""
echo "✓ 推理完成！Embeddings 已保存到: $CACHE_DIR"
echo ""

