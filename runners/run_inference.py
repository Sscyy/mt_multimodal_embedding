import torch
import numpy as np
import os
import glob
import argparse
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from utils.logger import setup_logger
import json
from dataset_func.loader import create_multimodal_dataloader
import torch.distributed as dist
from datetime import timedelta 

class EmbeddingExtractor:
    """Embedding 提取器"""

    def __init__(self, model, processor, device='cuda'):
        self.model = model
        self.processor = processor
        self.device = device
        self.model.eval()

    def extract_embedding(self, inputs):

        with torch.no_grad():
            # 移到设备
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            # 前向传播
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            # 获取最后一层隐藏状态
            last_hidden_state = outputs.hidden_states[-1]  # [B, L, D]

            # 使用 attention_mask 进行 mean pooling
            attention_mask = inputs.get('attention_mask')
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
                sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled = sum_embeddings / sum_mask
            else:
                pooled = last_hidden_state.mean(dim=1)

            return pooled


def load_model(checkpoint_path, base_model_path, device='cuda', raw_model=False):

    logger.info(f"基础模型路径: {base_model_path}")
    logger.info(f"检查点路径: {checkpoint_path}")

    # 加载基础模型
    processor = AutoProcessor.from_pretrained(
        base_model_path,
        min_pixels=256*28*28,
        max_pixels=1280*28*28
    )

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16
    )

    logger.info(f"✓ 基础模型加载完成")

    if raw_model:
        model = base_model
        print('use raw model')
    else:
    # 加载 LoRA adapter
        logger.info(f"加载 LoRA 权重...")
        model = PeftModel.from_pretrained(
            base_model,
            checkpoint_path,
            is_trainable=False
        )
        print('use lora model')

    model = model.to(device)
    logger.info(f"✓ LoRA 权重加载完成，模型移至 {device}")

    # 获取配置
    embedding_dim = base_model.config.text_config.hidden_size
    logger.info(f"Embedding 维度: {embedding_dim}")

    return model, processor, embedding_dim


def extract_and_save_embeddings(embedding_extractor, dataloader, cache_dir, mrl_dims,
                                 is_distributed=False, global_rank=0, world_size=1,
                                 flush_interval=50):

    if global_rank == 0:
        logger.info("开始提取 embeddings（完整维度，不归一化）...")
        if is_distributed:
            logger.info(f"  分布式模式: 使用 {world_size} 张 GPU")

    shard_dir = os.path.join(cache_dir, f'GPU_{global_rank}')
    os.makedirs(shard_dir, exist_ok=True)

    sample_buffer = []   # 每条含 embedding 的完整记录
    total_samples = 0

    def flush_to_disk(start_batch, end_batch):
        """将 buffer 写入 chunk_{start_batch}-{end_batch}.jsonl，然后清空 buffer"""
        if not sample_buffer:
            return
        chunk_path = os.path.join(shard_dir, f'chunk_{start_batch}-{end_batch}.jsonl')
        with open(chunk_path, 'w', encoding='utf-8') as f:
            for record in sample_buffer:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        logger.info(f"[Rank {global_rank}] chunk_{start_batch}-{end_batch}.jsonl 写入完成 ({len(sample_buffer)} 条)")
        sample_buffer.clear()

    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"[Rank {global_rank}] 提取", disable=(global_rank != 0))):
        image_inputs = batch.get('image_inputs')
        text_inputs = batch.get('text_inputs')

        if image_inputs is None or text_inputs is None:
            logger.warning(f"[Rank {global_rank}] Batch {batch_idx}: 缺少输入，跳过")
            continue

        image_emb = embedding_extractor.extract_embedding(image_inputs)  # [B, hidden_size]
        text_emb = embedding_extractor.extract_embedding(text_inputs)    # [B, hidden_size]

        # 不做归一化，分别转 numpy
        image_np = image_emb.float().cpu().numpy()
        text_np  = text_emb.float().cpu().numpy()

        texts_list = batch.get('texts', [])
        image_paths_list = batch.get('image_paths', [])
        item_ids_list = batch.get('item_id', [])
        feed_dtypes_list = batch.get('feed_dtype', [])

        for i in range(image_np.shape[0]):
            text_val = texts_list[i] if i < len(texts_list) else None
            if isinstance(text_val, str):
                text_val = text_val.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
            sample_buffer.append({
                'item_id':         item_ids_list[i] if i < len(item_ids_list) else None,
                'feed_dtype':      feed_dtypes_list[i] if i < len(feed_dtypes_list) else None,
                'image_path':      image_paths_list[i] if i < len(image_paths_list) else None,
                'text':            text_val,
                'image_embedding': image_np[i].tolist(),   # list[float]，图片 embedding
                'text_embedding':  text_np[i].tolist(),    # list[float]，文本 embedding
            })

        total_samples += image_np.shape[0]

        # 每 flush_interval 个 batch 写一个新文件，文件名记录 batch 范围
        if (batch_idx + 1) % flush_interval == 0:
            start = batch_idx + 1 - flush_interval
            flush_to_disk(start, batch_idx)

    # 最后一次 flush（尾部不足 flush_interval 的部分）
    last_start = (batch_idx + 1) // flush_interval * flush_interval
    flush_to_disk(last_start, batch_idx)

    logger.info(f"✓ [Rank {global_rank}] 推理完成: {total_samples} 个样本")
    print(f"✓ [Rank {global_rank}] 推理完成: {total_samples} 个样本")


def parse_args():
    parser = argparse.ArgumentParser(description="推理脚本：提取 embeddings")

    # 模型路径
    parser.add_argument("--checkpoint_path", type=str, required=True,
                       help="训练好的检查点路径")
    parser.add_argument("--base_model_path", type=str, required=True,
                       help="基础模型路径")

    # 数据路径
    parser.add_argument("--data", type=str, required=True,
                       help="数据路径（支持 glob）")

    # 缓存配置
    parser.add_argument("--cache_dir", type=str, required=True,
                       help="Embedding 缓存目录")

    # 推理配置
    parser.add_argument("--mrl_dims", type=int, nargs='+', default=None,
                       help="MRL 维度列表，例如 --mrl_dims 128 256 512")

    # 计算配置
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda",
                       help="推理设备（cuda/cpu）")

    # 日志配置
    parser.add_argument("--log_dir", type=str, default="./logs/inference")

    parser.add_argument("--raw_model", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    # 判断是否启用分布式
    rank_env = int(os.environ.get('RANK', -1))
    world_size_env = int(os.environ.get('WORLD_SIZE', 1))

    is_distributed = (rank_env != -1) and (world_size_env > 1)
    print(f'是否启动分布式：{is_distributed}')

    if is_distributed:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(minutes=600),
            device_id=torch.device(f'cuda:{local_rank}')  # 消除 barrier device unknown 警告
        )
        global_rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = f'cuda:{local_rank}'
    else:
        global_rank = 0
        local_rank = 0
        world_size = 1
        device = args.device

    # 设置日志
    global logger
    logger = setup_logger(
        log_dir=args.log_dir,
        name='inference',
        exp_name='extract-embeddings'
    )

    logger.info(f'是否启动分布式：{is_distributed}, rank={global_rank}, world_size={world_size}')

    if global_rank == 0:
        logger.info("="*80)
        logger.info("推理任务：提取 embeddings")
        logger.info("="*80)

    # 1. 加载模型
    model, processor, embedding_dim = load_model(
        args.checkpoint_path,
        args.base_model_path,
        device=device,
        raw_model=args.raw_model
    )

    # 2. 创建 embedding 提取器
    embedding_extractor = EmbeddingExtractor(model, processor, device=device)

    data_files = glob.glob(args.data)
    # data_files.sort()


    dataloader = create_multimodal_dataloader(
        processor=processor,
        data_files=data_files,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        file_type="parquet",
        num_proc_map=30,
        shuffle=False,
        dataset_name="数据集",
        use_distributed=is_distributed,
        return_raw_data=True
    )

    if global_rank == 0:
        logger.info(f"✓ DataLoader 创建完成")

    # 3. 边推理边保存（每 flush_interval 个 batch 落盘，避免 CPU 内存 OOM）
    mrl_dims = args.mrl_dims

    extract_and_save_embeddings(
        embedding_extractor,
        dataloader,
        cache_dir=args.cache_dir,
        mrl_dims=mrl_dims,
        is_distributed=is_distributed,
        global_rank=global_rank,
        world_size=world_size,
        flush_interval=500
    )

    if global_rank == 0:
        logger.info("")
        logger.info("="*80)
        logger.info("✓ 推理完成！")
        logger.info(f"Embedding 分片已保存到: {args.cache_dir}/GPU_*/")
        logger.info("="*80)

    # 清理分布式环境
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
