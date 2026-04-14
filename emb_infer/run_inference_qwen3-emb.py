import torch
import numpy as np
import os
import glob
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from torch.utils.data import DataLoader
import torch.distributed as dist
from datetime import timedelta


# ─────────────────────────────────────────────
# Pooling
# ─────────────────────────────────────────────

def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:

    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]


# ─────────────────────────────────────────────
# Dataset / DataLoader
# ─────────────────────────────────────────────

def build_dataloader(tokenizer, data_files, batch_size, num_workers,
                     instruction, max_length,
                     rank=0, world_size=1):

    # rank0 先加载触发缓存生成，其他 rank 等待，避免多进程同时写缓存冲突
    if world_size > 1:
        if rank == 0:
            load_dataset("parquet", data_files=data_files, split="train")
        dist.barrier()
    dataset = load_dataset("parquet", data_files=data_files, split="train")

    if world_size > 1:
        dataset = dataset.shard(num_shards=world_size, index=rank)
        print(f"[Rank {rank}] shard 后大小: {len(dataset):,}")

    def collate_fn(batch):
        batch_pictures    = [item.get('picture')    for item in batch]
        batch_item_ids    = [item.get('item_id')    for item in batch]
        batch_feed_dtypes = [item.get('feed_dtype') for item in batch]
        batch_contents    = [item.get('content')    for item in batch]

        # ── 拼接 instruction + content ──
        # Qwen3-Embedding 推荐格式：
        #   有 instruction 时：  "<instruct>{instruction}\n{text}"
        #   无 instruction 时：  直接传 text
        if instruction:
            texts = [f"<instruct>{instruction}\n{t}" for t in batch_contents]
        else:
            texts = list(batch_contents)

        # ── Tokenize（left padding，right truncation） ──
        encoded = tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )

        return {
            'model_inputs': encoded,        # input_ids / attention_mask
            'item_id':      batch_item_ids,
            'feed_dtype':   batch_feed_dtypes,
            'picture':      batch_pictures,
            'content':      batch_contents,
        }

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    print(f"✓ [Rank {rank}] DataLoader 创建完成，batch 数: {len(dataloader):,}")
    return dataloader


# ─────────────────────────────────────────────
# 模型加载
# ─────────────────────────────────────────────

def load_model(checkpoint_path, base_model_path, device='cuda', raw_model=False):
    """
    加载 Qwen3-Embedding 模型与 tokenizer。

    Qwen3-Embedding 是纯 decoder 文本模型，用 AutoTokenizer + AutoModel 加载。
    tokenizer padding_side 设为 'left'（官方推荐），批量推理时最后 token 始终是有效 token。
    """
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        padding_side='left',
    )

    base_model = AutoModel.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
    )

    if raw_model:
        model = base_model
        print('use raw model')
    else:
        print('加载 LoRA 权重...')
        model = PeftModel.from_pretrained(
            base_model,
            checkpoint_path,
            is_trainable=False,
        )
        print('use lora model')

    model = model.to(device)
    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────────
# Embedding 提取器
# ─────────────────────────────────────────────

class EmbeddingExtractor:

    def __init__(self, model, device='cuda'):

        self.model = model
        self.device = device

    def extract_embedding(self, inputs: dict) -> np.ndarray:

        with torch.no_grad():
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            outputs = self.model(
                **inputs,
                output_hidden_states=False,
                return_dict=True,
            )

            last_hidden_state = outputs.last_hidden_state      # [B, L, D]
            attention_mask    = inputs['attention_mask']

            # Qwen3-Embedding：取最后一个有效 token 的 hidden state
            pooled = last_token_pool(last_hidden_state, attention_mask)  # [B, D]

        return pooled.float().cpu().numpy()


# ─────────────────────────────────────────────
# 推理 + 写出
# ─────────────────────────────────────────────

def extract_and_save_embeddings(embedding_extractor, dataloader, cache_dir,
                                global_rank=0, flush_interval=500):

    os.makedirs(cache_dir, exist_ok=True)

    schema = pa.schema([
        ('item_id',        pa.string()),
        ('feed_dtype',     pa.string()),
        ('picture',        pa.string()),
        ('content',        pa.string()),
        ('text_embedding', pa.list_(pa.float32())),
    ])

    item_ids_buf    = []
    feed_dtypes_buf = []
    pictures_buf    = []
    contents_buf    = []
    text_emb_buf    = []
    total_samples   = 0
    chunk_idx       = 0

    def flush_to_disk():
        nonlocal chunk_idx
        if not item_ids_buf:
            return
        table = pa.table({
            'item_id':        item_ids_buf,
            'feed_dtype':     feed_dtypes_buf,
            'picture':        pictures_buf,
            'content':        contents_buf,
            'text_embedding': text_emb_buf,
        }, schema=schema)
        chunk_path = os.path.join(cache_dir, f'gpu{global_rank}_chunk{chunk_idx}.parquet')
        pq.write_table(table, chunk_path)

        item_ids_buf.clear()
        feed_dtypes_buf.clear()
        pictures_buf.clear()
        contents_buf.clear()
        text_emb_buf.clear()
        chunk_idx += 1

    for batch_idx, batch in enumerate(
        tqdm(dataloader, desc=f"[Rank {global_rank}] 提取", disable=(global_rank != 0))
    ):
        model_inputs = batch['model_inputs']
        emb_np = embedding_extractor.extract_embedding(model_inputs)   # [B, D] float32

        item_ids_list    = batch.get('item_id',    [])
        feed_dtypes_list = batch.get('feed_dtype', [])
        pictures_list    = batch.get('picture',    [])
        contents_list    = batch.get('content',    [])

        for i in range(emb_np.shape[0]):
            item_ids_buf.append(str(item_ids_list[i]))
            feed_dtypes_buf.append(feed_dtypes_list[i])
            pictures_buf.append(pictures_list[i] if pictures_list else None)
            contents_buf.append(contents_list[i] if contents_list else None)
            text_emb_buf.append(emb_np[i].tolist())

        total_samples += emb_np.shape[0]

        if (batch_idx + 1) % flush_interval == 0:
            flush_to_disk()

    # 尾部 flush
    flush_to_disk()

    print(f"✓ [Rank {global_rank}] 推理完成: {total_samples} 个样本")


# ─────────────────────────────────────────────
# 参数 & 入口
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="推理脚本（Qwen3-Embedding）：提取 embeddings（读预处理后 parquet）"
    )

    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="LoRA 检查点路径；与 --raw_model 二选一，raw_model 时可不填")
    parser.add_argument("--base_model_path", type=str, required=True,
                        help="Qwen3-Embedding 基础模型路径")
    parser.add_argument("--data",            type=str, required=True,
                        help="预处理后 parquet 路径（支持 glob，如 /path/*.parquet）")
    parser.add_argument("--cache_dir",       type=str, required=True,
                        help="Embedding 缓存输出目录")
    parser.add_argument("--batch_size",      type=int, default=8)
    parser.add_argument("--num_workers",     type=int, default=4)
    parser.add_argument("--device",          type=str, default="cuda")
    parser.add_argument("--raw_model",       action="store_true",
                        help="直接使用基础模型，不加载 LoRA")
    parser.add_argument("--max_length",      type=int, default=512,
                        help="tokenizer 最大序列长度（默认 512）")
    parser.add_argument("--instruction",     type=str, default="",
                        help="拼在文本前的任务指令（Qwen3-Embedding 推荐格式），留空则不添加")

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.raw_model and not args.checkpoint_path:
        raise ValueError("非 raw_model 模式下必须通过 --checkpoint_path 指定 LoRA 检查点路径")

    # ── 分布式初始化 ──
    rank_env       = int(os.environ.get('RANK', -1))
    world_size_env = int(os.environ.get('WORLD_SIZE', 1))
    is_distributed = (rank_env != -1) and (world_size_env > 1)

    if is_distributed:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', timeout=timedelta(minutes=600))
        global_rank = dist.get_rank()
        world_size  = dist.get_world_size()
        device      = f'cuda:{local_rank}'
    else:
        global_rank = 0
        local_rank  = 0
        world_size  = 1
        device      = args.device

    print(f'是否启动分布式：{is_distributed}, rank={global_rank}, world_size={world_size}')

    # ── 模型 ──
    model, tokenizer = load_model(
        checkpoint_path=args.checkpoint_path,
        base_model_path=args.base_model_path,
        device=device,
        raw_model=args.raw_model,
    )
    embedding_extractor = EmbeddingExtractor(
        model=model,
        device=device,
    )

    # ── DataLoader ──
    data_files = glob.glob(args.data)
    if not data_files:
        raise FileNotFoundError(f"未找到匹配的 parquet 文件：{args.data}")

    dataloader = build_dataloader(
        tokenizer=tokenizer,
        data_files=data_files,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        instruction=args.instruction,
        max_length=args.max_length,
        rank=global_rank,
        world_size=world_size,
    )

    # ── 推理 ──
    extract_and_save_embeddings(
        embedding_extractor=embedding_extractor,
        dataloader=dataloader,
        cache_dir=args.cache_dir,
        global_rank=global_rank,
        flush_interval=500,
    )

    if global_rank == 0:
        print("✓ 推理完成！")
        print(f"Embedding 分片已保存到: {args.cache_dir}/gpu*_chunk*.parquet")

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
