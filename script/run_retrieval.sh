#!/bin/bash

PROJECT_ROOT="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# 缓存配置
CACHE_DIR="./faiss_eval/embeddings_cache"  # Embedding 缓存目录

# 检索配置
NUM_QUERIES=10        # 随机抽取的查询样本数
K_VALUES=10            # Top-K 检索的 K 值

# 输出文件配置
OUTPUT_FILE="./faiss_eval/results/retrieval_results.json"

# 日志配置
LOG_DIR="./logs/retrieval"

echo "=========================================="
echo "步骤 2: 检索 - FAISS 检索"
echo "=========================================="

python runners/run_retrieval.py \
    --cache_dir $CACHE_DIR \
    --num_queries $NUM_QUERIES \
    --k_values $K_VALUES \
    --output_file $OUTPUT_FILE \
    --log_dir $LOG_DIR

# 检查检索是否成功
if [ ! -f "$OUTPUT_FILE" ]; then
    echo "❌ 检索失败，未找到输出文件"
    exit 1
fi

echo ""
echo "=========================================="
echo "✓ 检索完成！"
echo "=========================================="
echo "结果文件: $OUTPUT_FILE"
echo ""
