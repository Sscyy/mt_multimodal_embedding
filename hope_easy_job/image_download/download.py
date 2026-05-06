import os
from concurrent.futures import ThreadPoolExecutor
from func import read_parquet_file, downloadImage
from tqdm import tqdm
from functools import partial

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/label_preprocessed/content'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def process_sample(data):
    """处理单个样本，返回 (是否处理, 是否成功)"""
    picture   = data.get("picture", "")
    feed_dtype = data.get("feed_dtype")
    item_id   = str(data.get("item_id", ""))

    # 检查图片URL
    if not picture or len(picture) == 0:
        return (True, False)  # 处理了但失败（空图片）
    
    # 下载图片
    ret = downloadImage(item_id, feed_dtype, picture)
    if ret != 1:
        print(f"pic_url err: {item_id}")
        return (True, False)  # 处理了但失败
        
    return (True, True)  # 处理成功


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────
    
total_processed = 0
total_success   = 0
total_failed    = 0

total_batches = len(file_list)

with ThreadPoolExecutor(max_workers=60) as executor:
    
    for batch_idx, file_group in enumerate(
        tqdm(chunks(file_list, 1), total=total_batches, desc="文件批次"), start=1
    ):
        batch_datas = []
        for f in tqdm(file_group, desc="读取数据", leave=False):
            batch_datas.extend(read_parquet_file(f))
    
        print(f"本批次处理 {len(file_group)} 个文件，共 {len(batch_datas)} 条记录...")
            
        results = list(tqdm(
            executor.map(process_sample, batch_datas),
            total=len(batch_datas),
            desc="下载处理",
            leave=False
        ))

        batch_success = sum(1 for _, success in results if success)
        batch_failed  = len(results) - batch_success

        total_failed    += batch_failed
        total_success   += batch_success
        total_processed += len(results)

        print(f"--> 本批次：成功 {batch_success} 张，失败 {batch_failed} 张")
        print(f"    累计：处理 {total_processed} 张，成功 {total_success} 张，失败 {total_failed} 张\n")

# 最终统计
print(f"\n{'='*80}")
print(f"【全部完成】")
print(f"{'='*80}\n")
print(f"  总处理张数：{total_processed} 张")
print(f"  总成功：{total_success} 张")
print(f"  总失败：{total_failed} 张")
