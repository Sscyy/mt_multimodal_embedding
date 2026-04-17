import torch
import numpy as np
import os
import glob
from tqdm import tqdm
from transformers import Blip2Processor, Blip2Model
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from torch.utils.data import DataLoader
import torch.distributed as dist
from datetime import timedelta


# ─────────────────────────────────────────────
# 硬编码参数
# ─────────────────────────────────────────────

BASE_MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/lianhongrui/infer/huggingface.co/Salesforce/blip2-itm-vit-g"
PREPROCESSED_DIR = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/content/*.parquet"
CACHE_DIR = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/all_items_emb/blip2_itm_vitg"
BATCH_SIZE = 128
NUM_WORKERS = 30
MAX_LENGTH = 512
FLUSH_INTERVAL = 500


# ─────────────────────────────────────────────
# Dataset / DataLoader
# ─────────────────────────────────────────────

def build_dataloader(processor, data_files, batch_size, num_workers,
                     max_length, rank=0, world_size=1):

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

        # BLIP2 用 processor 做 tokenize，仅文本模式（无图片）
        encoded = processor(
            text=list(batch_contents),
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        return {
            'model_inputs': encoded,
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

def load_model(base_model_path, device='cuda'):
    """
    加载 BLIP2-ITM-ViT-G 模型与 processor。
    使用 Blip2Model（包含 vision encoder + Q-Former + language model）。
    推理时只用文本，经 get_text_features 走 language model encoder，
    对最后一层所有 token 做 attention_mask weighted mean pooling 得到 embedding。
    """
    processor = Blip2Processor.from_pretrained(base_model_path)

    model = Blip2Model.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
    )

    model = model.to(device)
    model.eval()
    return model, processor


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

            # 仅文本模式：get_text_features 走 language model encoder
            # 返回 BaseModelOutputWithPooling，last_hidden_state: [B, seq_len, D]
            text_outputs = self.model.get_text_features(
                input_ids=inputs['input_ids'],
                attention_mask=inputs.get('attention_mask'),
            )

            last_hidden = text_outputs.last_hidden_state  # [B, seq_len, D]

            # attention_mask weighted mean pooling，排除 padding token
            attention_mask = inputs['attention_mask']     # [B, seq_len]
            mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)  # [B, seq_len, 1]
            pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            # pooled: [B, D]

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

    flush_to_disk()
    print(f"✓ [Rank {global_rank}] 推理完成: {total_samples} 个样本")


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

def main():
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
        device      = 'cuda'

    print(f'是否启动分布式：{is_distributed}, rank={global_rank}, world_size={world_size}')

    # ── 模型 ──
    model, processor = load_model(
        base_model_path=BASE_MODEL_PATH,
        device=device,
    )
    embedding_extractor = EmbeddingExtractor(model=model, device=device)

    # ── DataLoader ──
    data_files = glob.glob(PREPROCESSED_DIR)
    if not data_files:
        raise FileNotFoundError(f"未找到匹配的 parquet 文件：{PREPROCESSED_DIR}/*.parquet")

    dataloader = build_dataloader(
        processor=processor,
        data_files=data_files,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        max_length=MAX_LENGTH,
        rank=global_rank,
        world_size=world_size,
    )

    # ── 推理 ──
    extract_and_save_embeddings(
        embedding_extractor=embedding_extractor,
        dataloader=dataloader,
        cache_dir=CACHE_DIR,
        global_rank=global_rank,
        flush_interval=FLUSH_INTERVAL,
    )

    if global_rank == 0:
        print("✓ 推理完成！")
        print(f"Embedding 分片已保存到: {CACHE_DIR}/gpu*_chunk*.parquet")

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
