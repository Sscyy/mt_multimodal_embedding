import os
from concurrent.futures import ThreadPoolExecutor
from func import read_parquet_file, getViewPath, existsImage
from tqdm import tqdm

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample/20260128'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def check_need_download(data):

    picture = data.get("picture", "")
    feed_dtype = data.get('feed_dtype', "")

    # 根据 feed_dtype 获取 item_id
    if feed_dtype == 'POI_WAIMAI':
        item_id = str(data.get("poi_id", ""))
    else:
        item_id = str(data.get("item_id", ""))

    image_path = getViewPath(item_id, feed_dtype, picture)
    image_exists = existsImage(image_path)

    if image_exists == 1:
        return (feed_dtype, 1, 0, 1)  # (类型, 总数, 需下载数, 已存在数)
    else:
        return (feed_dtype, 1, 1, 0)  # (类型, 总数, 需下载数, 已存在数)

if __name__ == "__main__":

    print(f"数据目录: {dir_path}")
    print(f"共 {len(file_list)} 个 parquet 文件")

    total_need_download = 0
    total_correct_exists = 0
    total_processed = 0

    # 按 feed_dtype 分类统计
    dtype_stats = {}  # {feed_dtype: {'total': 0, 'need_download': 0, 'exists': 0}}

    print("\n统计需要下载的图片")

    for file_group in tqdm(chunks(file_list, 10), desc="处理文件批次", total=(len(file_list) + 9) // 10):
        batch_datas = []
        for f in file_group:
            batch_datas.extend(read_parquet_file(f))

        current_len = len(batch_datas)

        # 使用线程池并行处理 - 统计需要下载
        with ThreadPoolExecutor(max_workers=120) as executor:
            download_results = list(tqdm(
                executor.map(check_need_download, batch_datas),
                total=len(batch_datas),
                desc="统计图片",
                leave=False
            ))

        # 按 feed_dtype 聚合统计
        for result in download_results:
            feed_dtype, total, need_download, exists = result

            if feed_dtype is None:
                continue

            if feed_dtype not in dtype_stats:
                dtype_stats[feed_dtype] = {'total': 0, 'need_download': 0, 'exists': 0}

            dtype_stats[feed_dtype]['total'] += total
            dtype_stats[feed_dtype]['need_download'] += need_download
            dtype_stats[feed_dtype]['exists'] += exists

        total_processed += current_len

    # 按 feed_dtype 显示详细统计
    print("按 feed_dtype 分类统计:")
 
    for feed_dtype in sorted(dtype_stats.keys()):
        stats = dtype_stats[feed_dtype]
        total = stats['total']
        need_download = stats['need_download']
        exists = stats['exists']
    
        print(f"  {feed_dtype}:")
        print(f"    总数: {total:,} 张")
        print(f"    需下载: {need_download:,} 张")
        print(f"    已存在: {exists:,} 张")