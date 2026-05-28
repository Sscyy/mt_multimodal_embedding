import torch
import os
import glob
import argparse
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from torch.utils.data import DataLoader
# from qwen_vl_utils import process_vision_info
# from PIL import Image
import torch.distributed as dist
from datetime import timedelta
# from dataset_func.image_processor import getViewPath

# ─────────────────────────────────────────────
# Dataset / DataLoader
# ─────────────────────────────────────────────

def build_dataloader(processor, data_files, batch_size, num_workers,
                     rank=0, world_size=1):

    # def map_fn(item):
    #     picture = item.get("picture")
    #     item_id = item.get("item_id")
    #     feed_dtype = item.get("feed_dtype")
    #     if not picture or not item_id:
    #         item["local_picture"] = None
    #         return item
    #     item["local_picture"] = getViewPath(item_id, feed_dtype, picture)
    #     return item

    # def filter_fn(item):
    #     pic = item.get("local_picture")
    #     if not pic or not os.path.exists(pic):
    #         return False
    #     if os.path.getsize(pic) <= 100:
    #         return False
    #     try:
    #         with Image.open(pic) as img:
    #             img.verify()
    #         with Image.open(pic) as img:
    #             img.convert("RGB")
    #         return True
    #     except Exception:
    #         return False

    # rank0 先加载触发缓存生成，其他 rank 等待，避免多进程同时写缓存冲突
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
        batch_pictures    = [item.get('picture')    for item in batch]
        batch_item_ids    = [item.get("item_id")    for item in batch]
        batch_feed_dtypes = [item.get("feed_dtype") for item in batch]
        batch_contents    = [item.get("content")    for item in batch]

        # ── 图片输入（暂时注释）──
        # messages_image = []
        # for image_path in batch_pictures:
        #     messages_image.append([{
        #         "role": "user",
        #         "content": [{"type": "image", "image": image_path}]
        #     }])
        #
        # image_texts, image_inputs_list = [], []
        # for msg in messages_image:
        #     image_inputs, _ = process_vision_info(msg)
        #     image_texts.append(
        #         processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        #     )
        #     image_inputs_list.append(image_inputs)
        #
        # inputs_image = processor(
        #     text=image_texts,
        #     images=image_inputs_list,
        #     return_tensors="pt",
        #     padding=True
        # )

        # ── 文本输入（content，截断到 512 token） ──
        truncated_contents = []
        for text in batch_contents:
            tokens = processor.tokenizer(
                text, add_special_tokens=False, truncation=True, max_length=1024
            )
            truncated_contents.append(
                processor.tokenizer.decode(tokens["input_ids"], skip_special_tokens=True)
            )

        messages_text = []
        for text in truncated_contents:
            messages_text.append([{
                "role": "user",
                "content": [{"type": "text", "text": text}]
            }])

        text_texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
            for msg in messages_text
        ]
        inputs_text = processor(
            text=text_texts,
            images=None,
            return_tensors="pt",
            padding=True
        )

        return {
            # "image_inputs": inputs_image,  # 图片输入，暂时注释
            "text_inputs":  inputs_text,
            "item_id":      batch_item_ids,
            "feed_dtype":   batch_feed_dtypes,
            "picture":      batch_pictures,
            "content":      batch_contents,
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


class EmbeddingExtractor:

    def __init__(self, model, processor, device='cuda'):
        self.model = model
        self.processor = processor
        self.device = device
        self.model.eval()

    def extract_embedding(self, inputs):
        with torch.no_grad():
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            last_hidden_state = outputs.hidden_states[-1]  # [B, L, D]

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

    processor = AutoProcessor.from_pretrained(
        base_model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28
    )

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16
    )

    if raw_model:
        model = base_model
        print('use raw model')
    else:
        print(f"加载 LoRA 权重...")
        model = PeftModel.from_pretrained(
            base_model,
            checkpoint_path,
            is_trainable=False
        )
        print('use lora model')

    model = model.to(device)
    
    return model, processor



# ─────────────────────────────────────────────
# 推理 + 写出
# ─────────────────────────────────────────────

def extract_and_save_embeddings(embedding_extractor, dataloader, cache_dir,
                                  global_rank=0,
                                 flush_interval=500):

    os.makedirs(cache_dir, exist_ok=True)

    schema = pa.schema([
        ('item_id',         pa.string()),
        ('feed_dtype',      pa.string()),
        ('picture',         pa.string()),
        ('content',         pa.string()),
        # ('image_embedding', pa.list_(pa.float32())),  # 图片 embedding，暂时注释
        ('text_embedding',  pa.list_(pa.float32())),
    ])

    item_ids_buf    = []
    feed_dtypes_buf = []
    pictures_buf    = []
    contents_buf    = []
    # image_emb_buf   = []  # 图片 embedding buffer，暂时注释
    text_emb_buf    = []
    total_samples   = 0
    chunk_idx       = 0

    def flush_to_disk():
        nonlocal chunk_idx
        if not item_ids_buf:
            return
        table = pa.table({
            'item_id':         item_ids_buf,
            'feed_dtype':      feed_dtypes_buf,
            'picture':         pictures_buf,
            'content':         contents_buf,
            # 'image_embedding': image_emb_buf,  # 图片 embedding，暂时注释
            'text_embedding':  text_emb_buf,
        }, schema=schema)
        chunk_path = os.path.join(cache_dir, f'gpu{global_rank}_chunk{chunk_idx}.parquet')
        pq.write_table(table, chunk_path)

        item_ids_buf.clear()
        feed_dtypes_buf.clear()
        pictures_buf.clear()
        contents_buf.clear()
        # image_emb_buf.clear()  # 暂时注释
        text_emb_buf.clear()
        chunk_idx += 1

    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"[Rank {global_rank}] 提取", disable=(global_rank != 0))):
        # image_inputs = batch.get('image_inputs')  # 图片输入，暂时注释
        text_inputs  = batch.get('text_inputs')

        # image_emb = embedding_extractor.extract_embedding(image_inputs)  # 暂时注释
        text_emb  = embedding_extractor.extract_embedding(text_inputs)

        # image_np = image_emb.float().cpu().numpy()  # 暂时注释
        text_np  = text_emb.float().cpu().numpy()

        item_ids_list    = batch.get('item_id', [])
        feed_dtypes_list = batch.get('feed_dtype', [])

        pictures_list = batch.get('picture', [])
        contents_list    = batch.get('content', [])

        for i in range(text_np.shape[0]):
            item_ids_buf.append(str(item_ids_list[i]))
            feed_dtypes_buf.append(feed_dtypes_list[i])
            pictures_buf.append(pictures_list[i] if pictures_list else None)
            contents_buf.append(contents_list[i] if contents_list else None)
            # image_emb_buf.append(image_np[i].tolist())  # 暂时注释
            text_emb_buf.append(text_np[i].tolist())

        total_samples += text_np.shape[0]

        if (batch_idx + 1) % flush_interval == 0:
            flush_to_disk()

    # 尾部 flush
    flush_to_disk()

    print(f"✓ [Rank {global_rank}] 推理完成: {total_samples} 个样本")

# ─────────────────────────────────────────────
# 参数 & 入口
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="推理脚本：提取 embeddings（读预处理后 parquet）")

    parser.add_argument("--checkpoint_path", type=str, required=True, help="训练好的检查点路径")
    parser.add_argument("--base_model_path",  type=str, required=True, help="基础模型路径")
    parser.add_argument("--data",      type=str, required=True, help="预处理后 parquet 路径（支持 glob）")
    parser.add_argument("--cache_dir", type=str, required=True, help="Embedding 缓存目录")
    parser.add_argument("--batch_size",  type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device",      type=str, default="cuda")
    parser.add_argument("--raw_model",   action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    # ── 分布式初始化 ──
    rank_env      = int(os.environ.get('RANK', -1))
    world_size_env = int(os.environ.get('WORLD_SIZE', 1))
    is_distributed = (rank_env != -1) and (world_size_env > 1)
    print(f'是否启动分布式：{is_distributed}')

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
    model, processor = load_model(
        args.checkpoint_path,
        args.base_model_path,
        device=device,
        raw_model=args.raw_model
    )
    embedding_extractor = EmbeddingExtractor(model, processor, device=device)

    # ── DataLoader（直接读预处理后的 parquet） ──
    data_files = glob.glob(args.data)
    dataloader = build_dataloader(
        processor=processor,
        data_files=data_files,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        rank=global_rank,
        world_size=world_size,
    )

    # ── 推理 ──
    extract_and_save_embeddings(
        embedding_extractor,
        dataloader,
        cache_dir=args.cache_dir,
        global_rank=global_rank,
        flush_interval=500
    )

    if global_rank == 0:
        print("✓ 推理完成！")
        print(f"Embedding 分片已保存到: {args.cache_dir}/gpu*_chunk*.parquet")

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
