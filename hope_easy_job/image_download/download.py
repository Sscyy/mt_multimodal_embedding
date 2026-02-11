import os
from concurrent.futures import ThreadPoolExecutor
from func import read_parquet_file, downloadImage
from tqdm import tqdm
import math
from functools import partial

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample/20260128'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

# 【优化】定义要处理的所有 feed_dtype 类型
FEED_TYPES_TO_PROCESS = [ 'POI_LVYOU' , 'SKU_LINGSHOU', 'DEAL_GROUP']

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def process_sample(data, target_feed_dtype):
    """处理单个样本，返回 (是否处理, 是否成功)"""
    picture = data.get("picture", "")
    feed_dtype = data.get('feed_dtype')

    if feed_dtype != target_feed_dtype:
        return (False, False)  # 不处理
    
    if feed_dtype != "POI_WAIMAI":
        item_id = str(data.get("item_id", ""))
    else:
        item_id = data.get("poi_id", "")
        if math.isnan(float(item_id)):
            return (True, False)
        item_id = str(int(float(item_id)))

    # 检查图片URL
    if not picture or len(picture) == 0:
        return (True, False)  # 处理了但失败（空图片）
    
    # 下载图片
    ret = downloadImage(item_id, feed_dtype, picture)
    if ret != 1:
        print(f"pic_url err: {item_id}")
        return (True, False)  # 处理了但失败
        
    return (True, True)  # 处理成功

# 全局统计
global_total_processed = 0
global_total_success = 0
global_total_failed = 0

# 计算总批次数
total_batches = (len(file_list) + 9) // 10
    
# 【优化】外层循环：依次处理每个 feed_dtype
for feed_type_idx, target_feed_dtype in enumerate(FEED_TYPES_TO_PROCESS, start=1):

    print(f"\n{'='*80}")
    print(f"【{feed_type_idx}/{len(FEED_TYPES_TO_PROCESS)}】开始处理类型：{target_feed_dtype}")
    print(f"{'='*80}\n")

    type_total_processed = 0
    type_total_success = 0
    type_total_failed = 0
    
    with ThreadPoolExecutor(max_workers=60) as executor:
    
        for batch_idx, file_group in enumerate(tqdm(chunks(file_list, 10), total=total_batches, desc=f"文件批次({target_feed_dtype})"), start=1):
            
            batch_datas = []
            for f in tqdm(file_group, desc="读取数据", leave=False):
                batch_datas.extend(read_parquet_file(f))

            print(f"本批次处理 {len(file_group)} 个文件，共 {len(batch_datas)} 条记录...")

            # 使用 partial 替代 lambda，避免闭包陷阱（更规范）
            process_fn = partial(process_sample, target_feed_dtype=target_feed_dtype)
            results = list(tqdm(
                executor.map(process_fn, batch_datas),
                total=len(batch_datas),
                desc=f"下载处理({target_feed_dtype})",
                leave=False
            ))

            # 统计：只统计处理过的数据（feed_dtype）
            processed_results = [r for r in results if r[0]]  # 只保留处理过的
            batch_success = sum(1 for _, success in processed_results if success)
            batch_failed = len(processed_results) - batch_success

            type_total_failed += batch_failed
            type_total_success += batch_success
            type_total_processed += len(processed_results)

            print(f"--> 本批次处理 {len(processed_results)} 张（{target_feed_dtype}）：成功 {batch_success} 张，失败 {batch_failed} 张")
            print(f"    本类型累计处理 {type_total_processed} 张，成功 {type_total_success} 张，失败 {type_total_failed} 张\n")

    # 类型统计
    print(f"\n【类型统计】{target_feed_dtype}：")
    print(f"  处理总数：{type_total_processed} 张")
    print(f"  成功：{type_total_success} 张")
    print(f"  失败：{type_total_failed} 张")

    # 更新全局统计
    global_total_processed += type_total_processed
    global_total_success += type_total_success
    global_total_failed += type_total_failed

# 最终统计
print(f"\n\n{'='*80}")
print(f"【全部完成】所有类型处理结束")
print(f"{'='*80}\n")
print(f"【全局统计】：")
print(f"  总处理张数：{global_total_processed} 张")
print(f"  总成功：{global_total_success} 张")
print(f"  总失败：{global_total_failed} 张")
