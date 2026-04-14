import os
import glob
import argparse
# from PIL import Image                                        # 图片相关，暂时注释
from datasets import load_dataset
# from concurrent.futures import ThreadPoolExecutor           # 图片下载相关，暂时注释
from dataset_func.image_processor import getViewPath        # 图片路径相关，暂时注释
from prompts import template_of
# from hope_easy_job.image_download.func import downloadImage # 图片下载相关，暂时注释


# ─────────────────────────────────────────────
# 1. 图片下载（暂时注释）
# ─────────────────────────────────────────────

# def download_item(item):
#     picture = item.get('picture')
#     feed_dtype = item.get('feed_dtype')
#     if not picture or not feed_dtype:
#         return
#
#     item_id = item.get('id')
#     if not item_id:  # 过滤 None 和 ''
#         return
#     item_id = str(item_id)
#
#     downloadImage(item_id, feed_dtype, picture)
#
#
# def download_images(dataset, num_threads=60):
#     print(f"开始下载图片，共 {len(dataset):,} 条，线程数: {num_threads}")
#     with ThreadPoolExecutor(max_workers=num_threads) as executor:
#         list(executor.map(download_item, dataset))
#     print("图片下载完成")


# ─────────────────────────────────────────────
# 2. 计算图片路径（暂时注释）
# ─────────────────────────────────────────────

def get_image_path(item):
    picture   = item.get('picture')
    feed_dtype = item.get('feed_dtype')
    if not picture:
        return None
    item_id = item.get('id')
    if not item_id:  # 过滤 None 和 ''
        return None
    return getViewPath(str(item_id), feed_dtype, picture)


# ─────────────────────────────────────────────
# 3. 图片有效性校验（暂时注释）
# ─────────────────────────────────────────────

# def image_valid(image_path):
#     if not image_path:
#         return False
#     if not os.path.exists(image_path):
#         return False
#     if os.path.getsize(image_path) <= 100:
#         return False
#     try:
#         with Image.open(image_path) as img:
#             img.verify()
#         with Image.open(image_path) as img:
#             img.convert('RGB')
#         return True
#     except Exception:
#         return False  # 损坏图片，过滤掉


# ─────────────────────────────────────────────
# 4. map / filter 函数（供 dataset.map / filter 调用）
# ─────────────────────────────────────────────

def map_fn(item):
    """生成 content"""
    # # Step 1: 图片路径（暂时注释）
    item['image_path'] = get_image_path(item)

    # Step 2: 将 feed_dtype 映射为 dtype，供 prompts 模板使用
    item['dtype'] = item.get('feed_dtype')

    # Step 3: 文本模板 → content
    feed_dtype = item.get('feed_dtype')
    fn = template_of(feed_dtype)
    item['content'] = fn(item)

    return item


def filter_fn(item):
    """过滤掉 content 为空的样本"""
    # # 图片有效性过滤（暂时注释）
    # if not image_valid(item.get('image_path')):
    #     return False
    if not item.get('content'):
        return False
    return True


# ─────────────────────────────────────────────
# 5. 主流程
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="预处理：文本模板生成（图片相关暂时注释）")
    parser.add_argument("--input",          type=str, required=True, help="原始 orc 路径（支持 glob）")
    parser.add_argument("--output",         type=str, required=True, help="输出 parquet 目录")
    parser.add_argument("--num_workers",    type=int, default=16,    help="map/filter 并行进程数")
    parser.add_argument("--node_rank",      type=int, default=0,     help="当前节点序号（多机分片用）")
    parser.add_argument("--num_nodes",      type=int, default=1,     help="总节点数（多机分片用）")
    # parser.add_argument("--download_threads", type=int, default=60,  help="图片下载线程数（暂时注释）")
    return parser.parse_args()


def main():
    args = parse_args()

    data_files = sorted(glob.glob(args.input))
    print(f"读取原始数据: {args.input}，共 {len(data_files)} 个文件")

    # 多机分片：每台机器只处理属于自己的文件（步长切片，保证均匀分布）
    if args.num_nodes > 1:
        data_files = data_files[args.node_rank::args.num_nodes]
        print(f"[node {args.node_rank}/{args.num_nodes}] 分配到 {len(data_files)} 个文件")

    os.makedirs(args.output, exist_ok=True)

    batch_size = 400  # 每组文件数
    total = 0
    chunk_idx = 0

    for batch_start in range(0, len(data_files), batch_size):
        batch_files = data_files[batch_start: batch_start + batch_size]

        dataset = load_dataset("parquet", data_files=batch_files, split="train",
                               keep_in_memory=True)

        # # 下载图片（暂时注释）
        # download_images(dataset, num_threads=args.download_threads)

        #  生成 content（多进程 CPU）
        dataset = dataset.map(map_fn, num_proc=args.num_workers)

        #  过滤空 content
        dataset = dataset.filter(filter_fn, num_proc=args.num_workers)

        #  只保留推理需要的列（暂时去掉 image_path）
        # keep_cols = ['id', 'feed_dtype', 'content']
        keep_cols = ['id', 'feed_dtype', 'picture', 'content'] 
        dataset = dataset.select_columns(keep_cols)
        dataset = dataset.rename_column('id', 'item_id')

        #  落盘（文件名带 node_rank 前缀，避免多机写入同名文件）
        out_path = os.path.join(args.output, f"preprocessed_n{args.node_rank}_{chunk_idx:05d}.parquet")
        dataset.to_parquet(out_path)

        total += len(dataset)
        chunk_idx += 1
        del dataset  # 显式释放内存

    print(f"\n预处理完成，共 {total:,} 条，输出目录: {args.output}")


if __name__ == "__main__":
    main()
