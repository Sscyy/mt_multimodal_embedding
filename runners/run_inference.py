import torch
import torch.nn.functional as F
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


class EmbeddingExtractor:
    """Embedding 提取器"""

    def __init__(self, model, processor, device='cuda'):
        self.model = model
        self.processor = processor
        self.device = device
        self.model.eval()

    def extract_embedding(self, inputs):
        """提取 embedding（不做归一化，由外层统一处理）"""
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

            # pooled = F.normalize(pooled, p=2, dim=1)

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


def extract_and_save_embeddings(embedding_extractor, dataloader, cache_dir, skip_batches=0, max_samples=None, mrl_dim=None,
                                 is_distributed=False, global_rank=0, world_size=1):
    

    if global_rank == 0:
        logger.info("开始提取 embeddings...")
        if mrl_dim:
            print(f"  MRL 模式: 截断到 {mrl_dim} 维")
        else:
            print(f"  完整维度模式")
        if is_distributed:
            print(f"  分布式模式: 使用 {world_size} 张 GPU")

    all_embeddings = []
    all_samples = []

    sample_count = 0
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="提取 embeddings", disable=(global_rank != 0))):

        if batch_idx == skip_batches and global_rank == 0:
            logger.info(f"第一个 batch 的 keys: {list(batch.keys())}")
    
        # 跳过前 N 个 batch
        if batch_idx < skip_batches:
            continue

        # 检查是否达到 max_samples
        if max_samples and sample_count >= max_samples:
            if global_rank == 0:
                logger.info(f"已达到最大样本数 {max_samples}，停止提取")
            break

        image_inputs = batch.get('image_inputs')
        text_inputs = batch.get('text_inputs')

        if image_inputs is None or text_inputs is None:
            if global_rank == 0:
                logger.warning(f"Batch {batch_idx}: 缺少 image_inputs 或 text_inputs，跳过")
            continue

        # 分别提取图片和文本的 embedding
        image_emb = embedding_extractor.extract_embedding(image_inputs)  # [B, D]
        text_emb = embedding_extractor.extract_embedding(text_inputs)    # [B, D]

        batch_size = image_emb.shape[0]

        # MRL 截断（如果指定了 mrl_dim）
        if mrl_dim is not None:
            image_emb = image_emb[:, :mrl_dim]
            text_emb = text_emb[:, :mrl_dim]

        combined_emb = torch.cat([image_emb, text_emb], dim=1)

        # L2 归一化（对 concat 后的向量）
        combined_emb = F.normalize(combined_emb, p=2, dim=1)

        # 转换为 float32
        all_embeddings.append(combined_emb.float().cpu().numpy())

        texts_list = batch.get('texts', [None])
        image_paths_list = batch.get('image_paths', [None])

        for i in range(batch_size):
            sample_data = {
                'index': len(all_samples),
                'image_path': image_paths_list[i] if i < len(image_paths_list) else None,
                'text': texts_list[i] if i < len(texts_list) else None,
            }
            all_samples.append(sample_data)

        sample_count += batch_size

    all_embeddings = np.vstack(all_embeddings) if all_embeddings else np.array([])

    if global_rank == 0:
        logger.info(f"✓ GPU{global_rank} 提取完成: {len(all_embeddings)} 个样本")

    # 在分布式模式下，汇聚所有 GPU 的数据到主进程
    if is_distributed:
        all_embeddings_list = [None] * world_size
        all_samples_list = [None] * world_size

        dist.gather_object(all_embeddings, all_embeddings_list if global_rank == 0 else None, dst=0)
        dist.gather_object(all_samples, all_samples_list if global_rank == 0 else None, dst=0)

        if global_rank == 0:
            # 合并来自所有 GPU 的数据
            combined_embeddings = []
            combined_samples = []
            sample_offset = 0

            for gpu_id, (embs, samples) in enumerate(zip(all_embeddings_list, all_samples_list)):
                if len(embs) > 0:
                    combined_embeddings.append(embs)

                # 更新样本的 index
                for sample in samples:
                    sample['index'] = sample_offset
                    sample['gpu_id'] = gpu_id  # 记录来自哪张 GPU
                    combined_samples.append(sample)
                    sample_offset += 1

            all_embeddings = np.vstack(combined_embeddings) if combined_embeddings else np.array([])
            all_samples = combined_samples

            logger.info(f"✓ 所有 GPU 数据汇聚完成")

    # 只在主进程保存
    if global_rank == 0:
        logger.info(f"✓ 提取完成:")
        logger.info(f"  总样本数: {len(all_embeddings)}")
        logger.info(f"  Embedding 维度: {all_embeddings.shape[1] if len(all_embeddings) > 0 else 0}")
        if mrl_dim:
            logger.info(f"  (MRL: {mrl_dim} x 2 = {mrl_dim * 2} 维)")
        else:
            logger.info(f"  (完整维度)")

        # 保存到缓存
        save_embeddings_cache(all_embeddings, all_samples, cache_dir, mrl_dim=mrl_dim)

    return all_embeddings, all_samples


def save_embeddings_cache(embeddings, all_samples, cache_dir, mrl_dim=None):
    """保存 embedding 缓存"""
    
    os.makedirs(cache_dir, exist_ok=True)

    logger.info(f"保存 embedding 缓存到: {cache_dir}")

    # 保存单个 embedding 文件
    if len(embeddings) > 0:
        # 文件名加上维度信息，方便区分
        if mrl_dim:
            emb_file = f'embeddings_mrl_{mrl_dim}.npy'
        else:
            emb_file = 'embeddings.npy'
        np.save(os.path.join(cache_dir, emb_file), embeddings)
        logger.info(f"✓ Embeddings 已保存: {embeddings.shape}")

    # 保存样本数据
    with open(os.path.join(cache_dir, 'all_samples.json'), 'w', encoding='utf-8') as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)
    logger.info(f"✓ 样本数据已保存")

    # 保存元信息
    meta_info = {
        'samples_count': len(all_samples),
        'embedding_dim': embeddings.shape[1] if len(embeddings) > 0 else 0,
        'mode': 'concat',
        'mrl_dim': mrl_dim,  # 记录 MRL 维度
    }
    with open(os.path.join(cache_dir, 'meta_info.json'), 'w', encoding='utf-8') as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=2)
    logger.info(f"✓ 元信息已保存")

    logger.info(f"✓ 缓存保存完成: {cache_dir}")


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
    parser.add_argument("--max_samples", type=int, default=None,
                       help="最大样本数")
    parser.add_argument("--skip_batches", type=int, default=0,
                       help="跳过前 N 个 batch")
    parser.add_argument("--mrl_dim", type=int, default=None,
                       help="MRL 维度")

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

    # ✓ 判断是否启用分布式（只有 world_size > 1 时才真正启用）
    rank_env = int(os.environ.get('RANK', -1))
    world_size_env = int(os.environ.get('WORLD_SIZE', 1))

    # 只有当真正有多张卡时，才启用分布式
    is_distributed = (rank_env != -1) and (world_size_env > 1)
    print(f'是否启动分布式：{is_distributed}')

    if is_distributed:
        dist.init_process_group(backend='nccl')
        global_rank = dist.get_rank()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)  # ✓ 用 local_rank，而不是 global_rank
        device = f'cuda:{local_rank}'
    
    else:
        global_rank = 0
        local_rank = 0
        world_size = 1
        device = args.device

    # 设置日志 (只在主进程输出)
    global logger
    logger = setup_logger(
        log_dir=args.log_dir,
        name='inference',
        exp_name='extract-embeddings'
    )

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

    # 3. 加载数据 (只在主进程读取文件列表，然后广播给其他进程)
    if global_rank == 0:
        data_files = sorted(glob.glob(args.data))
        if not data_files:
            raise ValueError(f"未找到数据: {args.data}")
        logger.info(f"找到 {len(data_files)} 个数据文件")
    else:
        data_files = None

    # 广播数据文件列表
    if is_distributed:
        data_files = [data_files] if global_rank == 0 else [None]
        dist.broadcast_object_list(data_files, src=0)
        data_files = data_files[0]

    dataloader = create_multimodal_dataloader(
        processor=processor,
        data_files=data_files,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        file_type="parquet",
        num_proc_map=32,
        shuffle=False,
        dataset_name="数据集",
        use_distributed=is_distributed,  # 启用分布式数据加载
        return_raw_data=True  # 返回原始文本和图片路径
    )

    if global_rank == 0:
        logger.info(f"✓ DataLoader 创建完成")

    # 4. 提取 embeddings 并保存
    extract_and_save_embeddings(
        embedding_extractor,
        dataloader,
        args.cache_dir,
        skip_batches=args.skip_batches,
        max_samples=args.max_samples,
        mrl_dim=args.mrl_dim,
        is_distributed=is_distributed,
        global_rank=global_rank,
        world_size=world_size
    )

    if global_rank == 0:
        logger.info("")
        logger.info("="*80)
        logger.info("✓ 推理完成！")
        logger.info(f"Embedding 缓存已保存到: {args.cache_dir}")
        logger.info(f"下一步：运行检索脚本")
        logger.info(f"  python faiss_eval/run_retrieval.py --cache_dir {args.cache_dir}")
        logger.info("="*80)

    # 清理分布式环境
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
