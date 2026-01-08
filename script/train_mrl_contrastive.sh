#!/bin/bash

MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/20260105/...parquet"  # 记得改一下

OUTPUT_DIR="./output/mrl_contrastive_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="./logs/mrl_contrastive_$(date +%Y%m%d_%H%M%S)"

python -m runners.run_mrl_contrastive \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${DATASET_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --num_epochs 3 \
    --batch_size 8 \
    --learning_rate 2e-5 \
    --warmup_steps 100 \
    --mrl_output_dim 1024 \
    --mrl_nesting_dims 128 256 512 1024 \
    --temperature 0.07 \
    --log_interval 10 \
    --save_interval 500 \
    --mixed_precision

echo "训练完成！"
echo "模型: ${OUTPUT_DIR}"
echo "日志: ${LOG_DIR}"