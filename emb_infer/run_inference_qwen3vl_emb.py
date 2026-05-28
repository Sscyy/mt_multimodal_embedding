import torch
import torch.nn.functional as F
import numpy as np
import os
import glob
from tqdm import tqdm
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel, Qwen3VLModel, Qwen3VLConfig
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.modeling_outputs import ModelOutput
from dataclasses import dataclass
from typing import Optional, Union
from transformers.cache_utils import Cache
from qwen_vl_utils.vision_process import process_vision_info
from peft import PeftModel
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from torch.utils.data import DataLoader
import torch.distributed as dist
from datetime import timedelta


# ─────────────────────────────────────────────
# 官方 Qwen3-VL-Embedding 模型定义
# 直接复用 github.com/QwenLM/Qwen3-VL-Embedding 源码
# ─────────────────────────────────────────────

@dataclass
class Qwen3VLForEmbeddingOutput(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    attention_mask: Optional[torch.Tensor] = None


class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    _checkpoint_conversion_mapping = {}
    accepts_loss_kwargs = False
    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(self,
                input_ids: torch.LongTensor = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_values: Optional[Cache] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None,
                pixel_values: Optional[torch.Tensor] = None,
                pixel_values_videos: Optional[torch.FloatTensor] = None,
                image_grid_thw: Optional[torch.LongTensor] = None,
                video_grid_thw: Optional[torch.LongTensor] = None,
                cache_position: Optional[torch.LongTensor] = None,
                **kwargs,
    ) -> Qwen3VLForEmbeddingOutput:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        return Qwen3VLForEmbeddingOutput(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=attention_mask,
        )


# ─────────────────────────────────────────────
# Pooling：取最后一个有效 token（官方实现）
# ─────────────────────────────────────────────

def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    flipped = attention_mask.flip(dims=[1])
    last_one_pos = flipped.argmax(dim=1)
    col = attention_mask.shape[1] - last_one_pos - 1
    row = torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device)
    return last_hidden_states[row, col]


# ─────────────────────────────────────────────
# Dataset / DataLoader
# ─────────────────────────────────────────────

def build_dataloader(processor, data_files, batch_size, num_workers,
                     instruction, max_length,
                     rank=0, world_size=1):

    if world_size > 1:
        if rank == 0:
            load_dataset("parquet", data_files=data_files, split="train")
        dist.barrier()
    dataset = load_dataset("parquet", data_files=data_files, split="train")
    print(f"[Rank {rank}] 数据集大小: {len(dataset):,}")

    if world_size > 1:
        dataset = dataset.shard(num_shards=world_size, index=rank)
        print(f"[Rank {rank}] shard 后大小: {len(dataset):,}")

    def collate_fn(batch):
        batch_item_ids    = [item.get('item_id')    for item in batch]
        batch_feed_dtypes = [item.get('feed_dtype') for item in batch]
        batch_contents    = [item.get('content')    for item in batch]

        # ── 先用 tokenizer 截断 content，避免过长文本超出 max_length ──
        truncated_contents = []
        for text in batch_contents:
            tokens = processor.tokenizer(
                text, add_special_tokens=False, truncation=True,
                max_length=max_length - 64,  # 留出 instruction + template overhead
            )
            truncated_contents.append(
                processor.tokenizer.decode(tokens["input_ids"], skip_special_tokens=True)
            )

        # ── 构建 messages，instruction 走 system role ──
        # 官方格式：content 必须是 list of dict，不能是裸字符串
        # 无 instruction 时使用官方默认值 "Represent the user's input."
        system_text = instruction if instruction else "Represent the user's input."
        messages_list = []
        for text in truncated_contents:
            msg = [
                {"role": "system", "content": [{"type": "text", "text": system_text}]},
                {"role": "user",   "content": [{"type": "text", "text": text}]},
            ]
            messages_list.append(msg)

        # ── apply_chat_template（官方用 add_generation_prompt=True）──
        texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            for msg in messages_list
        ]

        # ── Processor tokenize（纯文本，无图片）──
        encoded = processor(
            text=texts,
            images=None,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        return {
            'model_inputs': encoded,
            'item_id':      batch_item_ids,
            'feed_dtype':   batch_feed_dtypes,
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

    processor = Qwen3VLProcessor.from_pretrained(
        base_model_path,
        padding_side='right',
    )

    base_model = Qwen3VLForEmbedding.from_pretrained(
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
    return model, processor


# ─────────────────────────────────────────────
# Embedding 提取器
# ─────────────────────────────────────────────

class EmbeddingExtractor:

    def __init__(self, model, device='cuda', normalize=True):
        self.model = model
        self.device = device
        self.normalize = normalize

    def extract_embedding(self, inputs: dict) -> np.ndarray:
        with torch.no_grad():
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            outputs = self.model(**inputs)

            # Qwen3VLForEmbedding.forward 直接返回 last_hidden_state
            last_hidden_state = outputs.last_hidden_state   # [B, L, D]
            attention_mask    = outputs.attention_mask

            pooled = last_token_pool(last_hidden_state, attention_mask)  # [B, D]

            if self.normalize:
                pooled = F.normalize(pooled, p=2, dim=-1)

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
        ('content',        pa.string()),
        ('text_embedding', pa.list_(pa.float32())),
    ])

    item_ids_buf    = []
    feed_dtypes_buf = []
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
            'content':        contents_buf,
            'text_embedding': text_emb_buf,
        }, schema=schema)
        chunk_path = os.path.join(cache_dir, f'gpu{global_rank}_chunk{chunk_idx}.parquet')
        pq.write_table(table, chunk_path)
        item_ids_buf.clear()
        feed_dtypes_buf.clear()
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
        contents_list    = batch.get('content',    [])

        for i in range(emb_np.shape[0]):
            item_ids_buf.append(str(item_ids_list[i]))
            feed_dtypes_buf.append(feed_dtypes_list[i])
            contents_buf.append(contents_list[i] if contents_list else None)
            text_emb_buf.append(emb_np[i].tolist())

        total_samples += emb_np.shape[0]

        if (batch_idx + 1) % flush_interval == 0:
            flush_to_disk()

    flush_to_disk()
    print(f"✓ [Rank {global_rank}] 推理完成: {total_samples} 个样本")


# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

CHECKPOINT_PATH = None
BASE_MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-Embedding-2B"
DATA            = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/120w_hitrate_click_content/*.parquet" 
CACHE_DIR       = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/hitrate_click_120w/emb/qwen3_vl_embedding" 
BATCH_SIZE      = 128        # VL 模型显存占用更大，batch size 适当调小
NUM_WORKERS     = 30
DEVICE          = "cuda"
RAW_MODEL       = True
MAX_LENGTH      = 512
INSTRUCTION     = ""        # 任务指令，留空则不添加 system prompt
NORMALIZE       = False     # 是否对 embedding 做 L2 归一化


def main():
    if not RAW_MODEL and not CHECKPOINT_PATH:
        raise ValueError("非 raw_model 模式下必须指定 CHECKPOINT_PATH")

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
        device      = DEVICE

    print(f'是否启动分布式：{is_distributed}, rank={global_rank}, world_size={world_size}')

    model, processor = load_model(
        checkpoint_path=CHECKPOINT_PATH,
        base_model_path=BASE_MODEL_PATH,
        device=device,
        raw_model=RAW_MODEL,
    )
    embedding_extractor = EmbeddingExtractor(
        model=model,
        device=device,
        normalize=NORMALIZE,
    )

    data_files = glob.glob(DATA)
    if not data_files:
        raise FileNotFoundError(f"未找到匹配的 parquet 文件：{DATA}")

    dataloader = build_dataloader(
        processor=processor,
        data_files=data_files,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        instruction=INSTRUCTION,
        max_length=MAX_LENGTH,
        rank=global_rank,
        world_size=world_size,
    )

    extract_and_save_embeddings(
        embedding_extractor=embedding_extractor,
        dataloader=dataloader,
        cache_dir=CACHE_DIR,
        global_rank=global_rank,
        flush_interval=500,
    )

    if global_rank == 0:
        print("✓ 推理完成！")
        print(f"Embedding 分片已保存到: {CACHE_DIR}/gpu*_chunk*.parquet")

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
