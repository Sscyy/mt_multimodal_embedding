#!/bin/bash
set -e

export PATH=$PATH:/home/hadoop-ba-dealrank/.local/bin

SCRIPT_DIR=$(cd "$(dirname "$0")"; pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# HuggingFace 缓存路径（远端存储）
export HF_HOME="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"

# 配置参数
CHECKPOINT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/Tokenizer/mt_mllm_pretrain/output/mrl_distributed/checkpoint_0.1b_train_v1_epoch1_step9333"
BASE_MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
RAW_DATA='/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/emb_infer_data/raw_data/300million/*.parquet'
# PREPROCESSED_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/hitrate/click"
# PREPROCESSED_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/hitrate/order"
# PREPROCESSED_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/auc/click"
PREPROCESSED_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/auc/order"

#hadoop fs -get viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh/20260329 /mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/emb_infer_data/raw_data/

pip3 install -r requirements.txt -i https://pip.sankuai.com/simple


export NCCL_IB_DISABLE=0  # 启用 InfiniBand
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=3600

# export NCCL_SOCKET_IFNAME=eth0

export OMP_NUM_THREADS=15
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DEVICE="cuda"

CACHE_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/hitrate/click_emb"


# 从 AFO_SPEC 解析 node_rank 和 num_nodes（与 hope_torch_distributed_launch.py 同源）
# read NODE_RANK NUM_NODES <<< $(python3 -c "
# import json, os
# spec = os.environ.get('AFO_SPEC', '').strip()
# if not spec or spec.lower() in ('null', 'none', '{}'):
#     print('0 1')
# else:
#     d = json.loads(spec)
#     print(d['taskId'], len(d['cluster']['worker']))
# ")
# echo "[preprocess] node_rank=${NODE_RANK}, num_nodes=${NUM_NODES}"

# python3 "${SCRIPT_DIR}/preprocess.py" \
#     --input "$RAW_DATA" \
#     --output "$PREPROCESSED_DIR" \
#     --num_workers 30 \
#     --node_rank  $NODE_RANK \
#     --num_nodes  $NUM_NODES

echo "开始infer"

LAUNCH_CMD=$(python3 "${PROJECT_ROOT}/hope_easy_job/hope_torch_distributed_launch.py")

$LAUNCH_CMD -m emb_infer.run_inference \
    --checkpoint_path $CHECKPOINT_PATH \
    --base_model_path $BASE_MODEL_PATH \
    --data "${PREPROCESSED_DIR}/*.parquet" \
    --cache_dir $CACHE_DIR \
    --batch_size 128 \
    --num_workers 16 \
    --device $DEVICE 
