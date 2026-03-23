import os
import glob
import argparse
from PIL import Image
from datasets import load_dataset
from dataset_func.image_processor import getViewPath
from prompts import template_of


# ─────────────────────────────────────────────
# 1. 计算图片路径
# ─────────────────────────────────────────────

def get_image_path(item):
    picture   = item.get('picture')
    feed_dtype = item.get('feed_dtype')
    if not picture:
        return None
    try:
        if feed_dtype != 'POI_WAIMAI':
            item_id = item.get('item_id')
            if item_id is None:
                return None
            real_id = int(item_id)
        else:
            poi_id = item.get('poi_id')
            if poi_id is None:
                return None
            real_id = int(float(poi_id))
        return getViewPath(real_id, feed_dtype, picture)
    except Exception:
        return None


# ─────────────────────────────────────────────
# 2. 图片有效性校验
# ─────────────────────────────────────────────

def image_valid(image_path):
    if not image_path:
        return False
    if not os.path.exists(image_path):
        return False
    if os.path.getsize(image_path) <= 100:
        return False
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.convert('RGB')
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────
# 3. map / filter 函数（供 dataset.map / filter 调用）
# ─────────────────────────────────────────────

def map_fn(item):
    """计算 image_path 并生成 content"""
    # Step 1: 图片路径
    item['image_path'] = get_image_path(item)

    # Step 2: 文本模板 → content
    feed_dtype = item.get('feed_dtype')
    try:
        fn = template_of(feed_dtype)
        item['content'] = fn(item)
    except Exception:
        item['content'] = None

    return item


def filter_fn(item):
    """过滤掉图片无效或 content 为空的样本"""
    if not image_valid(item.get('image_path')):
        return False
    content = item.get('content')
    if not content:
        return False
    return True


# ─────────────────────────────────────────────
# 4. 主流程
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="预处理：图片过滤 + 文本模板生成")
    parser.add_argument("--input",       type=str, required=True, help="原始 parquet 路径（支持 glob）")
    parser.add_argument("--output",      type=str, required=True, help="输出 parquet 目录")
    parser.add_argument("--num_workers", type=int, default=16,    help="map/filter 并行进程数")
    return parser.parse_args()


def main():
    args = parse_args()

    data_files = glob.glob(args.input)
    print(f"读取原始数据: {args.input}，共 {len(data_files)} 个文件")

    dataset = load_dataset("parquet", data_files=data_files, split="train")
    print(f"原始数据量: {len(dataset):,}")

    # print("Step 1: 计算图片路径 + 生成 content...")
    dataset = dataset.map(map_fn, num_proc=args.num_workers)

    # print("Step 2: 过滤无效图片和空 content...")
    dataset = dataset.filter(filter_fn, num_proc=args.num_workers)
    
    # Step 3: 只保留推理需要的列
    keep_cols = ['item_id', 'feed_dtype', 'image_path', 'content']
    dataset = dataset.select_columns(keep_cols)

    # Step 4: 落盘
    os.makedirs(args.output, exist_ok=True)
    dataset.to_parquet(os.path.join(args.output, "preprocessed.parquet"))

if __name__ == "__main__":
    main()
