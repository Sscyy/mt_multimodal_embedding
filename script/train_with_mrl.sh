#!/bin/bash

# 多模态大模型训练脚本 - 启用 MRL 模块


MODEL_VERSION="Qwen/Qwen3-VL-2B-Thinking"  
MODEL_PATH=

DATASET_PATH=

# 输出目录
OUTPUT_DIR=
LOG_DIR="./logs/mrl_training"

NUM_EPOCHS=3
BATCH_SIZE=4
LEARNING_RATE=2e-5
GRADIENT_ACCUMULATION_STEPS=4
MAX_GRAD_NORM=1.0
WARMUP_STEPS=100

USE_MRL="--use_mrl"  # 启用 MRL，注释掉这行则不使用 MRL
MRL_NESTING_DIMS=(8 16 32 64 128 256 512 1024)  
MRL_TEMPERATURE=0.05
MRL_POOLING_STRATEGY="mean"  # 'mean' 或 'last'

NUM_WORKERS=0
LOG_INTERVAL=10
SAVE_INTERVAL=1000


echo "开始训练多模态大模型 + MRL"
echo "模型路径: ${MODEL_PATH}"
echo "数据集路径: ${DATASET_PATH}"
echo "输出目录: ${OUTPUT_DIR}"

python -m runners.run \
    --pretrain_model_path "${MODEL_PATH}" \
    --dataset "${DATASET_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --num_epochs ${NUM_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --learning_rate ${LEARNING_RATE} \
    --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
    --max_grad_norm ${MAX_GRAD_NORM} \
    --warmup_steps ${WARMUP_STEPS} \
    --num_workers ${NUM_WORKERS} \
    --log_interval ${LOG_INTERVAL} \
    --save_interval ${SAVE_INTERVAL} \
    ${USE_MRL} \
    --mrl_nesting_dims ${MRL_NESTING_DIMS[@]} \
    --mrl_temperature ${MRL_TEMPERATURE} \
    --mrl_pooling_strategy ${MRL_POOLING_STRATEGY} \
    --mixed_precision \
    --use_main_picture_only \
    --print_model_param

echo "=================================="
echo "训练完成！"
echo "模型保存在: ${OUTPUT_DIR}"
echo "日志保存在: ${LOG_DIR}"
echo "=================================="
