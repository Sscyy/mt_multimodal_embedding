import logging
from datasets import load_dataset
from torch.utils.data import DataLoader
from PIL import Image
import torch
from transformers import AutoProcessor
import argparse
from dataset_func.image_processor import getViewPath,existsImage
from qwen_vl_utils import process_vision_info
from torch.utils.data import random_split

logger = logging.getLogger('training')

def create_multimodal_dataloader(
    processor,
    data_files,
    file_type="parquet",
    train_batch_size=8,
    eval_batch_size=200,
    num_workers_train=8,
    num_workers_eval=16,
    train_ratio = 50/51
    # use_main_picture_only=True
):
    """
    生成多模态 DataLoader
    :param processor: transformers 的 AutoProcessor 实例
    :param data_files: json 数据文件路径list集合
    :param batch_size: 批大小
    :param num_workers: DataLoader 的多进程数
    :param use_main_picture_only: 是否只使用主图（True），否则主图+副图
    :return: PyTorch DataLoader
    """

    logger.info("开始创建 DataLoader")
    logger.info("数据加载配置:")
    logger.info(f"  - 数据文件: {data_files}")
    logger.info(f"  - 文件类型: {file_type}")
    logger.info(f"  - train Batch Size: {train_batch_size}")
    logger.info(f"  - test Batch Size: {eval_batch_size}")
    logger.info(f"  - train Num Workers: {num_workers_train}")
    logger.info(f"  - test Num Workers: {num_workers_eval}")

    def preprocess_fn(item):

        # 图片路径
        all_pictures = item["all_pictures"]
        # 这里只返回路径，实际图片加载在 collate_fn
        text = item['text']
        return {
            "all_pictures": all_pictures,
            "text": text
        }

    def collate_fn(batch):
        batch_pics = [item["all_pictures"] for item in batch]
        batch_texts = [item["text"] for item in batch]

        # 加载图片
        images = []
        for pics in batch_pics:
            # img_byte4 = Image.open(pics[0]).convert("RGB")
            images.append(pics[0])

        # 只用主图还是全部图片
        # if use_main_picture_only:
        #     flat_images = [img_list[0] for img_list in images]
        # else:
        #     # 如果模型支持多图，可以直接传递 images
        #     flat_images = images  # 注意：processor是否支持多张图片输入

# ===== 处理图片输入 =====
        messages_batch = []
        for text, image in zip(batch_texts, images):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image","image": image},
                        # {"type": "text", "text": text}
                    ]
                }
            ]
            messages_batch.append(messages)
        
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
        messages_batch_text = []
        for text, image in zip(batch_texts, images):
            messages = [
                {
                    "role": "user",
                    "content": [
                        # {"type": "image","image": image},
                        {"type": "text", "text": text}
                    ]
                }
            ]
            messages_batch_text.append(messages)
        
        texts = []
        # image_inputs_list = []
        for messages in messages_batch_text:
            # image_inputs, video_inputs = process_vision_info(messages)

            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)

            # image_inputs_list.append(image_inputs)


        # processor 处理
        inputs_text = processor(
            text=texts,
            images=None,
            return_tensors="pt",
            padding=True
        )

        return {'image_inputs':inputs_image,
                'text_inputs':inputs_text}
    
    def map_fn(item):
        # 构造 all_pictures 字段（主图 + 副图）
        all_pictures = [item["picture"]] + item.get("other_pictures", [])
        # 批量转换路径
        all_pictures = [
            getViewPath(item["item_id"], item["feed_dtype"], pic)
            for pic in all_pictures
        ]
        # 覆盖原字段
        item["all_pictures"] = all_pictures
        text = f'{item["title"]} {item["description"]} {item["brand_name"]} {item["cate_name"]}'
        item['text'] = text

        return item

    
    def filter_fn(item):
        all_pictures = item["all_pictures"]
        # 只要有一张图片存在就保留
        return any(existsImage(pic) == 1 for pic in all_pictures)


    # 加载数据集
    dataset = load_dataset(file_type, data_files=data_files, split="train")
    dataset = dataset.map(map_fn, num_proc=8)
    dataset = dataset.filter(filter_fn, num_proc=8)
    dataset.set_transform(preprocess_fn)

    total_size = len(dataset)
    train_size = int(total_size * train_ratio)
    eval_size = total_size - train_size
    train_dataset, eval_dataset = random_split(
        dataset,
        [train_size, eval_size],
        generator=torch.Generator().manual_seed(2333)
    )
    # 封装 collate_fn 以传入 processor
    def lambda_collate(batch):
        return collate_fn(batch)

    logger.info("创建 DataLoader...")
    try:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            collate_fn=lambda_collate,
            num_workers=num_workers_train
        )
        logger.info(f"  ✓ 训练 DataLoader: 总样本数={len(train_dataloader)}, Batch数: {len(train_dataloader):,}, Workers={num_workers_train}")
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=eval_batch_size,
            shuffle=False,  
            collate_fn=lambda_collate,
            num_workers=num_workers_eval
        )

        logger.info(f"  ✓ 测试 DataLoader: 总样本数={len(eval_dataloader)}, Batch数: {len(eval_dataloader):,}, Workers={num_workers_eval}")

    except Exception as e:
        logger.error(f"✗ DataLoader 创建失败: {e}")
        raise
    return train_dataloader, eval_dataloader
