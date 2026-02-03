import os
from concurrent.futures import ThreadPoolExecutor
from func import read_parquet_file, downloadImage
from tqdm import tqdm

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample/20260128'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def process_sample(data):
    """处理单个样本，返回 (是否处理, 是否成功)"""
    picture = data.get("picture", "")
    item_id = str(data.get("item_id", ""))
    feed_dtype = data.get('feed_dtype')

    # 只处理 POI_HOTEL2
    if feed_dtype != 'POI_HOTEL2':
        return (False, False)  # 不处理
    
    # 检查图片URL
    if not picture or len(picture) == 0:
        return (True, False)  # 处理了但失败（空图片）
    
    # 下载图片
    ret = downloadImage(item_id, feed_dtype, picture)
    if ret != 1:
        print(f"pic_url err: {item_id}")
        return (True, False)  # 处理了但失败
        
    return (True, True)  # 处理成功

total_empty_count = 0
total_processed = 0

with ThreadPoolExecutor(max_workers=50) as executor:
    
    for file_group in chunks(file_list, 10):
        batch_datas = []
        for f in file_group:
            batch_datas.extend(read_parquet_file(f))

        print(f"本批次处理 {len(file_group)} 个文件，共 {len(batch_datas)} 条记录...")
    
        results = list(executor.map(process_sample, batch_datas))
    
        # 统计：只统计处理过的数据（POI_HOTEL2）
        processed_results = [r for r in results if r[0]]  # 只保留处理过的
        batch_success = sum(1 for _, success in processed_results if success)
        batch_failed = len(processed_results) - batch_success
    
        total_empty_count += batch_failed
        total_processed += len(processed_results)

        print(f"--> 本批次处理 {len(processed_results)} 张（POI_HOTEL2）：成功 {batch_success} 张，失败 {batch_failed} 张")
        print(f"    累计处理 {total_processed} 张，失败 {total_empty_count} 张\n")

print(f"\n最终统计：总处理 {total_processed} 张（POI_HOTEL2），失败 {total_empty_count} 张，成功 {total_processed - total_empty_count} 张。")
