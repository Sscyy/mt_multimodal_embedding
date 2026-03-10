#!/bin/bash

PROJECT_ROOT="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/suchenyan/mt_mllm_pretrain"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# 缓存配置
CACHE_DIR="./faiss_eval/eval_results"  # Embedding 缓存目录

# 检索配置
NUM_QUERIES=10        # 查询样本数
K_VALUES=60           # Top-K 检索的 K 值
MRL_DIM=64             # MRL 维度（空字符串表示完整维度，64/128/256 等表示截断维度）

# 输出文件配置
OUTPUT_FILE="./faiss_eval/results/retrieval_results${MRL_DIM:+_$MRL_DIM}.json"

# 日志配置
LOG_DIR="./logs/retrieval"

echo "=========================================="
echo "步骤 2: 检索 - FAISS 检索"
echo "  MRL 维度: ${MRL_DIM:-完整维度}"
echo "=========================================="

python runners/run_retrieval.py \
    --cache_dir $CACHE_DIR \
    --num_queries $NUM_QUERIES \
    --k_values $K_VALUES \
    --output_file $OUTPUT_FILE \
    --mrl_dim $MRL_DIM \
    --log_dir $LOG_DIR \
    --max_files 1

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
