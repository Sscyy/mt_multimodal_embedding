"""
清理错误的图片 (feed_dtype != 'DEAL_GROUP' 但已下载的)
"""
import os
from concurrent.futures import ThreadPoolExecutor
from func import read_parquet_file, getViewPath, existsImage
from tqdm import tqdm

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample/20260128'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def clean_wrong_images(data):
    """
    清理错误的图片 (feed_dtype != 'DEAL_GROUP' 但图片已存在)
    返回: 是否删除成功 (1 = 删除, 0 = 未删除)
    """
    picture = data.get("picture", "")
    feed_dtype = data.get('feed_dtype', "")

    if not picture:
        return 0

    # 只处理 feed_dtype 不是 DEAL_GROUP 的数据
    if feed_dtype == 'DEAL_GROUP':
        return 0

    item_id = str(data.get("item_id", "")) if feed_dtype != 'POI_WAIMAI' else str(data.get("poi_id", ""))
    image_path = getViewPath(item_id, 'DEAL_GROUP', picture)

    # 如果图片存在则删除
    if existsImage(image_path) == 1:
        try:
            os.remove(image_path)
            return 1
        except Exception as e:
            print(f"删除失败 {image_path}: {e}")
            return 0

    return 0

if __name__ == "__main__":

    print(f"数据目录: {dir_path}")
    print(f"共 {len(file_list)} 个 parquet 文件")

    total_deleted = 0
    total_processed = 0

    # 第一步: 清理错误的图片
    print("\n清理错误的图片 (feed_dtype != 'DEAL_GROUP' 但已下载的)")

    for file_group in tqdm(chunks(file_list, 10), desc="处理文件批次", total=(len(file_list) + 9) // 10):
        batch_datas = []
        for f in file_group:
            batch_datas.extend(read_parquet_file(f))

        current_len = len(batch_datas)

        # 使用线程池并行处理 - 清理错误图片
        with ThreadPoolExecutor(max_workers=200) as executor:
            delete_results = list(tqdm(
                executor.map(clean_wrong_images, batch_datas),
                total=len(batch_datas),
                desc="清理错误图片",
                leave=False
            ))

        batch_deleted = sum(delete_results)
        total_deleted += batch_deleted
        total_processed += current_len

        if batch_deleted > 0:
            print(f"  本批次删除: {batch_deleted} 张错误图片")

    print(f"  总处理数据: {total_processed:,} 条")
    print(f"  已删除错误图片: {total_deleted:,} 张")

