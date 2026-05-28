import os
import logging
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
from datasets import load_dataset
from PIL import Image
from qwen_vl_utils import process_vision_info
from dataset_func.image_processor import getViewPath

logger = logging.getLogger('training')


# ─────────────────────────────────────────────
# SkipBatchSampler：跳过前 N 个 batch，用于 step 级断点续训
# 参考 github.com/minimind 实现
# ─────────────────────────────────────────────

class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


INSTRUCTION = "Represent the user's input."
MAX_TEXT_TOKENS = 512  


def _build_messages(text: str, image_path: str) -> list:
    """构建单个样本的 conversation，文本 + 图片（若图片有效）"""
    content = []
    if image_path and os.path.exists(image_path) and os.path.getsize(image_path) > 100:
        try:
            with Image.open(image_path) as img:
                img.verify()
            content.append({"type": "image", "image": image_path,
                             "min_pixels": 256 * 28 * 28, "max_pixels": 1280 * 28 * 28})
        except Exception:
            pass  # 图片损坏则降级为纯文本
    content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
        {"role": "user",   "content": content},
    ]


def create_i2i_dataloader(
    processor,
    data_files,
    batch_size=8,
    num_workers=8,
    shuffle=True,
    use_distributed=False,
    max_samples=None,
    skip_steps=0,       # 续训时跳过的 optimizer step 数（已考虑 gc_num_steps）
    epoch=0,            # 当前 epoch，用于 DistributedSampler seed 复现数据顺序
):
    logger.info("开始创建 I2I DataLoader")

    # rank0 先加载触发缓存，其他 rank 等待
    if dist.is_initialized() and dist.get_rank() == 0:
        load_dataset("parquet", data_files=data_files, split="train")
    if dist.is_initialized():
        dist.barrier()

    dataset = load_dataset("parquet", data_files=data_files, split="train")
    logger.info(f"  - 原始数据集大小: {len(dataset):,}")

    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        logger.info(f"  - 截断至: {len(dataset):,}")

    def collate_fn(batch):
        # ── 提取字段 ──
        item_ids_a    = [item.get('item_id_a')    for item in batch]
        feed_dtypes_a = [item.get('feed_dtype_a') for item in batch]
        contents_a    = [item.get('content_a')    for item in batch]
        pictures_a    = [item.get('picture_a')    for item in batch]

        item_ids_b    = [item.get('item_id_b')    for item in batch]
        feed_dtypes_b = [item.get('feed_dtype_b') for item in batch]
        contents_b    = [item.get('content_b')    for item in batch]
        pictures_b    = [item.get('picture_b')    for item in batch]

        # ── 图片路径转换 ──
        def to_local_path(item_id, feed_dtype, picture):
            if not picture or not item_id:
                return None
            
            return getViewPath(item_id, feed_dtype, picture)


        local_pics_a = [to_local_path(iid, dt, pic)
                        for iid, dt, pic in zip(item_ids_a, feed_dtypes_a, pictures_a)]
        local_pics_b = [to_local_path(iid, dt, pic)
                        for iid, dt, pic in zip(item_ids_b, feed_dtypes_b, pictures_b)]

        # ── 文本截断 ──
        def truncate_text(text):
            if not text:
                return ""
            tokens = processor.tokenizer(
                text, add_special_tokens=False, truncation=True,
                max_length=MAX_TEXT_TOKENS,
            )
            return processor.tokenizer.decode(tokens["input_ids"], skip_special_tokens=True)

        texts_a = [truncate_text(t) for t in contents_a]
        texts_b = [truncate_text(t) for t in contents_b]

        # ── 构建 messages ──
        messages_a = [_build_messages(t, p) for t, p in zip(texts_a, local_pics_a)]
        messages_b = [_build_messages(t, p) for t, p in zip(texts_b, local_pics_b)]

        # ── apply_chat_template ──
        text_a = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                  for m in messages_a]
        text_b = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                  for m in messages_b]

        # ── 提取视觉信息 ──
        def get_vision_inputs(messages_list, texts_list):
            # process_vision_info 返回该条 message 的图片 list
            # 需要 flat 展开成 [img, img, ...] 传给 processor
            images_flat = []
            for msg in messages_list:
                try:
                    imgs, _ = process_vision_info(msg)
                    if imgs:
                        images_flat.extend(imgs)
                except Exception:
                    pass

            encoded = processor(
                text=texts_list,
                images=images_flat if images_flat else None,
                return_tensors="pt",
                padding=True,
            )
            return encoded

        inputs_a = get_vision_inputs(messages_a, text_a)
        inputs_b = get_vision_inputs(messages_b, text_b)

        return {
            'item_a_inputs': inputs_a,
            'item_b_inputs': inputs_b,
            'item_id_a':     item_ids_a,
            'item_id_b':     item_ids_b,
        }

    if use_distributed:
        if not dist.is_initialized():
            raise RuntimeError("use_distributed=True 但 torch.distributed 未初始化")
        base_sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=shuffle,
            seed=42,
        )
        # 与 minimind 一致：set_epoch 保证每个 epoch 数据顺序可复现
        base_sampler.set_epoch(epoch)
        logger.info(f"  - 分布式采样器: world_size={dist.get_world_size()}, rank={dist.get_rank()}, epoch={epoch}")
    else:
        base_sampler = None

    # skip_steps > 0 时用 SkipBatchSampler 跳过已训 batch
    # skip_steps 是 optimizer step 数，每个 optimizer step 对应 gc_num_steps 个 mini-batch
    # 但 DataLoader 层面跳过的是 mini-batch 数，调用方传入时需已换算好
    if skip_steps > 0:
        skip_sampler = SkipBatchSampler(
            sampler=base_sampler if base_sampler is not None else range(len(dataset)),
            batch_size=batch_size,
            skip_batches=skip_steps,
        )
        dataloader = DataLoader(
            dataset,
            batch_sampler=skip_sampler,
            collate_fn=collate_fn,
            num_workers=num_workers,
        )
        logger.info(f"  - SkipBatchSampler: 跳过前 {skip_steps} 个 mini-batch")
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=base_sampler,
            shuffle=(shuffle and base_sampler is None),
            collate_fn=collate_fn,
            num_workers=num_workers,
            drop_last=True,
        )

    logger.info(f"✓ I2I DataLoader 创建完成: 总样本={len(dataset):,}, Batch数={len(dataloader):,}")
    return dataloader
