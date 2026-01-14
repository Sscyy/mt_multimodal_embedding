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
from qwen_vl_utils import process_vision_info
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
    # use_main_picture_only=True
):
    """
    生成多模态 DataLoader
    :param processor: transformers 的 AutoProcessor 实例
    :param data_files: 数据文件路径
    :param batch_size: 批大小
    :param num_workers: DataLoader 的多进程数
    :param shuffle: 是否打乱数据
    :param dataset_name: 数据集名称(用于日志)
    :return: PyTorch DataLoader
    """

    logger.info(f"开始创建 {dataset_name} DataLoader")
    logger.info("数据加载配置:")
    # 处理单文件或多文件的日志输出
    if isinstance(data_files, list):
        logger.info(f"  - 数据文件数量: {len(data_files)}")
        logger.info(f"  - 数据文件列表: {data_files}")
    else:
        logger.info(f"  - 数据文件: {data_files}")
    logger.info(f"  - 文件类型: {file_type}")
    logger.info(f"  - Batch Size: {batch_size}")
    logger.info(f"  - Num Workers: {num_workers}")
    logger.info(f"  - 数据预处理并行数: {num_proc_map}")
    logger.info(f"  - Shuffle: {shuffle}")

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
        text = f'{item["title"]} {item["description"]} {item["brand_name"]}'
        item['text'] = text

        return item

    
    def filter_fn(item):
        all_pictures = item["all_pictures"]
        # 只要有一张图片存在就保留
        return any(existsImage(pic) == 1 for pic in all_pictures)


    # 加载数据集
    dataset = load_dataset(file_type, data_files=data_files, split="train")
    dataset = dataset.map(map_fn, num_proc=num_proc_map)
    dataset = dataset.filter(filter_fn, num_proc=num_proc_map)
    dataset.set_transform(preprocess_fn)

    # 封装 collate_fn 以传入 processor
    def lambda_collate(batch):
        return collate_fn(batch)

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
            shuffle=(shuffle and sampler is None),  # 有 sampler 时不使用 shuffle
            collate_fn=lambda_collate,
            num_workers=num_workers,
            pin_memory=True  # 加速 GPU 传输
        )
        logger.info(f"  ✓ {dataset_name} DataLoader: 总样本数={len(dataset):,}, Batch数={len(dataloader):,}, Workers={num_workers}")

    except Exception as e:
        logger.error(f"✗ DataLoader 创建失败: {e}")
        raise

    return dataloader
