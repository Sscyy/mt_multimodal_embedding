import logging
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
import torch
import torch.distributed as dist
from transformers import AutoProcessor
import argparse
from dataset_func.image_processor import getViewPath,existsImage
from utils.func import menu_json_parse
from qwen_vl_utils import process_vision_info
import math
import os
logger = logging.getLogger('training')

def create_multimodal_dataloader(
    processor,
    data_files, 
    batch_size=8,
    num_workers=8,
    file_type="parquet",
    num_proc_map=8,  # 数据预处理并行进程数
    shuffle=True,
    dataset_name="Dataset",  # 用于日志输出
    use_distributed=False,  # 是否使用分布式采样
    max_samples=None,  # 最大样本数，用于限制数据集大小
    return_raw_data=False,  # 是否返回原始文本和图片路径
    # use_main_picture_only=True
):

    logger.info(f"开始创建 {dataset_name} DataLoader")
    logger.info("数据加载配置:")
    # 处理单文件或多文件的日志输出
    if isinstance(data_files, list):
        logger.info(f"  - 数据文件数量: {len(data_files)}")
    else:
        logger.info(f"  - 数据文件: {data_files}")
    logger.info(f"  - 文件类型: {file_type}")
    logger.info(f"  - Batch Size: {batch_size}")
    logger.info(f"  - Num Workers: {num_workers}")
    logger.info(f"  - 数据预处理并行数: {num_proc_map}")
    logger.info(f"  - Shuffle: {shuffle}")


    def collate_fn(batch, return_raw_data=False):
        def build_ntp_label_ids(ntp_content_str, tokenizer):
            """
            Parse ntp_content (format: Q1\tA1|||Q2\tA2|||...) into token_ids and label_ids.
            question tokens get label=-100, answer tokens get label=their own token id.
            Returns (token_ids: list[int], label_ids: list[int])
            """
            if not ntp_content_str:
                return [], []

            token_ids = []
            label_ids = []

            qa_pairs = ntp_content_str.split("|||")
            for pair in qa_pairs:
                if "\t" not in pair:
                    continue
                question, answer = pair.split("\t", 1)

                q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
                a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

                token_ids.extend(q_ids)
                label_ids.extend([-100] * len(q_ids))

                token_ids.extend(a_ids)
                label_ids.extend(a_ids)

            return token_ids, label_ids

        batch_pics = [item["all_pictures"] for item in batch]
        batch_texts = [item["content"] for item in batch]
        batch_item_id = [item["item_id"] for item in batch]
        batch_feed_dtype = [item["feed_dtype"] for item in batch]
        batch_ntp_contents = [item.get("ntp_content", "") for item in batch]

        # 加载图片
        images = []
        for pics in batch_pics:
            # img_byte4 = Image.open(pics[0]).convert("RGB")
            images.append(pics[0])

        messages_batch = []
        messages_batch_text = []
        for text, image in zip(batch_texts, images):
            
            try:
                text_tokens = processor.tokenizer(text,add_special_tokens=False,truncation=True,max_length=512,)
                text = processor.tokenizer.decode(text_tokens['input_ids'], skip_special_tokens = True)
            except:
                text = text[:256] if len(text) > 256 else text
            

            messages_text = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text}
                    ]
                }
            ]
            messages_batch_text.append(messages_text)



            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image","image": image}
                    ]
                }
            ]
            messages_batch.append(messages)

        # ===== 构造 NTP 多模态 prompt =====
        messages_batch_ntp = []
        ntp_answer_token_ids_list = []
        ntp_answer_label_ids_list = []

        for text, image, ntp_content in zip(batch_texts, images, batch_ntp_contents):
            messages_ntp = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": text},
                    ]
                }
            ]
            messages_batch_ntp.append(messages_ntp)

            ans_token_ids, ans_label_ids = build_ntp_label_ids(ntp_content, processor.tokenizer)
            ntp_answer_token_ids_list.append(ans_token_ids)
            ntp_answer_label_ids_list.append(ans_label_ids)

    # ===== 处理图片输入 =====
        texts = []
        image_inputs_list = []
        for messages in messages_batch:
            image_inputs, video_inputs = process_vision_info(messages)

            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)

            image_inputs_list.append(image_inputs)


        # processor 处理
        inputs_image = processor(
            text=texts,
            images=image_inputs_list,
            return_tensors="pt",
            padding=True
        )

# ===== 处理文本输入 =====
        texts = []
        for messages in messages_batch_text:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)

        # processor 处理
        inputs_text = processor(
            text=texts,
            images=None,
            return_tensors="pt",
            padding=True
        )

        # ===== 处理 NTP 输入 =====
        ntp_texts = []
        ntp_image_inputs_list = []
        for messages in messages_batch_ntp:
            image_inputs_ntp, _ = process_vision_info(messages)
            text_ntp = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            ntp_texts.append(text_ntp)
            ntp_image_inputs_list.append(image_inputs_ntp)

        inputs_ntp = processor(
            text=ntp_texts,
            images=ntp_image_inputs_list,
            return_tensors="pt",
            padding=True,
        )

        # Build labels: prompt part = -100, answer part = real token ids
        prompt_len = inputs_ntp["input_ids"].shape[1]
        B = inputs_ntp["input_ids"].shape[0]

        max_ans_len = max((len(ids) for ids in ntp_answer_token_ids_list), default=0)

        if max_ans_len > 0:
            pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0

            ans_input_ids = torch.full((B, max_ans_len), pad_id, dtype=torch.long)
            ans_labels = torch.full((B, max_ans_len), -100, dtype=torch.long)

            for i, (tok_ids, lbl_ids) in enumerate(zip(ntp_answer_token_ids_list, ntp_answer_label_ids_list)):
                length = len(tok_ids)
                if length > 0:
                    ans_input_ids[i, :length] = torch.tensor(tok_ids, dtype=torch.long)
                    ans_labels[i, :length] = torch.tensor(lbl_ids, dtype=torch.long)

            full_input_ids = torch.cat([inputs_ntp["input_ids"], ans_input_ids], dim=1)
            ans_attention_mask = (ans_input_ids != pad_id).long()
            full_attention_mask = torch.cat([inputs_ntp["attention_mask"], ans_attention_mask], dim=1)
            prompt_labels = torch.full((B, prompt_len), -100, dtype=torch.long)
            full_labels = torch.cat([prompt_labels, ans_labels], dim=1)

            inputs_ntp["input_ids"] = full_input_ids
            inputs_ntp["attention_mask"] = full_attention_mask
            inputs_ntp["labels"] = full_labels
        else:
            inputs_ntp["labels"] = torch.full_like(inputs_ntp["input_ids"], -100)

        result = {
            'image_inputs': inputs_image,
            'text_inputs': inputs_text,
            'ntp_inputs': inputs_ntp,
        }
    
        # 如果需要返回原始数据
        if return_raw_data:
            result['texts'] = batch_texts  # 原始文本列表
            result['image_paths'] = [pics[0] if pics else None for pics in batch_pics]  # 主图路径列表
            result['item_id'] = batch_item_id
            result['feed_dtype'] = batch_feed_dtype

        return result

    def map_fn(item):
        # 构造 all_pictures 字段（主图 + 副图）
        picture = item.get('picture')
        # 检查 picture 是否为 None 或空
        if not picture:
            item["has_valid_id"] = False
            item["all_pictures"] = []
            item["ntp_content"] = ""
            return item
        all_pictures = [picture]
        feed_dtype = item['feed_dtype']

        pic_id = item['pic_id']
        if pic_id is None or math.isnan(float(pic_id)):
            item["has_valid_id"] = False
            item["all_pictures"] = []
            item["ntp_content"] = ""
            return item
        item["has_valid_id"] = True
        pic_id = int(float(pic_id))

        all_pictures = [
            getViewPath(pic_id, feed_dtype, pic)
            for pic in all_pictures
        ]
        item["all_pictures"] = all_pictures

        # 处理文本

        item["ntp_content"] = item.get("ntp_content", "")
        return item

    
    def filter_fn(item):
        if not item.get("has_valid_id", True):
            return False
        
        pic = item["all_pictures"][0]  # 只有一张图片
        if not pic or not os.path.exists(pic):
            return False

        if os.path.getsize(pic) <= 100:
            return False

        try:
            with Image.open(pic) as img:
                img.verify()  # 验证完整性
            with Image.open(pic) as img:
                img.convert('RGB')
            return True
        except Exception:
            return False


    def preprocess_fn(item):
        all_pictures = item["all_pictures"]
        text = item['content']
        return {
            "all_pictures": all_pictures,
            "text": text,
            "item_id": item.get('item_id'),
            "feed_dtype": item.get('feed_dtype'),
            "ntp_content": item.get('ntp_content', ''),
        }

    # 加载数据集
    def get_processed_dataset(file_type, data_files, num_proc_map):
        dataset = load_dataset(file_type, data_files=data_files, split="train")
        dataset = dataset.map(map_fn, num_proc=num_proc_map)
        dataset = dataset.filter(filter_fn, num_proc=num_proc_map) 
        return dataset

    if dist.is_initialized() and dist.get_rank() == 0:
        get_processed_dataset(file_type, data_files, num_proc_map)

    if dist.is_initialized():
        dist.barrier()
    
    dataset = get_processed_dataset(file_type, data_files, num_proc_map)
    

    if max_samples is not None:
        original_len = len(dataset)
        dataset = dataset.select(range(min(max_samples, original_len)))

    dataset.set_transform(preprocess_fn)

    # 封装 collate_fn 以传入 processor 和 return_raw_data
    def lambda_collate(batch):
        return collate_fn(batch, return_raw_data=return_raw_data)

    logger.info("创建 DataLoader...")
    try:
        # 分布式采样器
        sampler = None
        if use_distributed:
            if not dist.is_initialized():
                raise RuntimeError(
                    "要求使用分布式采样器 (use_distributed=True)，但 torch.distributed 未初始化！"
                    "请确保在创建 DataLoader 前调用 deepspeed.init_distributed() 或 torch.distributed.init_process_group()"
                )
            world_size = dist.get_world_size()
            rank = dist.get_rank()
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=2333
            )
            logger.info(f" 使用分布式采样器: world_size={world_size}, rank={rank}, shuffle={shuffle}")
            logger.info(f" 每个 GPU 将处理约 {len(dataset)//world_size} 个样本")

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(shuffle and sampler is None),
            collate_fn=lambda_collate,
            num_workers=num_workers,
            #drop_last=True,
        )
        logger.info(f"  ✓ {dataset_name} DataLoader: 总样本数={len(dataset):,}, Batch数={len(dataloader):,}, Workers={num_workers}")

    except Exception as e:
        logger.error(f"✗ DataLoader 创建失败: {e}")
        raise

    return dataloader
