#!/bin/bash
# script/train_contrastive.sh

MODEL_PATH="/home/hadoop-ba-dealrank/dolphinfs_hdd_hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
DATASET_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/20260105/part-00000-7a382705-7f15-455c-bfc7-1590a010d674-c000.snappy.parquet"

OUTPUT_DIR="./output/contrastive_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="./logs/contrastive_$(date +%Y%m%d_%H%M%S)"

python -m image_text_contrastive.run_contrastive \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${DATASET_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --num_epochs 1 \
    --batch_size 4 \
    --learning_rate 1e-4 \
    --warmup_steps 100 \
    --temperature 0.1 \
    --log_interval 10 \
    --save_interval 500 \
    --mixed_precision

echo "训练完成！"
echo "模型: ${OUTPUT_DIR}"
echo "日志: ${LOG_DIR}"