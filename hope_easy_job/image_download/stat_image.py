import os
from concurrent.futures import ThreadPoolExecutor
import math
from func import getViewPath, existsImage, read_parquet_file
from tqdm import tqdm

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample/20260128'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def process_sample(data):
    feed_dtype = data.get('feed_dtype')
    if feed_dtype != 'POI_WAIMAI':
        return 0  # 非POI_WAIMAI类目不统计
    picture = data.get("picture", "")
    item_id = data.get("poi_id", "")
    try:
        if math.isnan(float(item_id)):
            return 0  # 无效id不统计
    except Exception:
        pass
    item_id = str(int(float(item_id)))
    if not picture or len(picture) == 0:
        return 0  # 空图片不统计
    img_path = getViewPath(item_id, feed_dtype, picture)
    res = existsImage(img_path)
    if res == 1:
        return 0  # 已存在，不需要下载
    else:
        return 1  # 需要下载

total_need_download = 0
total_processed = 0

for batch_idx, file_group in enumerate(tqdm(chunks(file_list, 10)), start=1):
    if batch_idx < 4:
        continue
    batch_datas = []
    for f in tqdm(file_group,desc="读取数据"):
        batch_datas.extend(read_parquet_file(f))
    current_len = len(batch_datas)
    
    print(f"本批次处理 {len(file_group)} 个文件，共 {current_len} 条记录...")

    with ThreadPoolExecutor(max_workers=60) as executor:
        results = list(tqdm(executor.map(process_sample, batch_datas),total = len(batch_datas), desc = '统计图片'))

    batch_need_download = sum(results)
    total_need_download += batch_need_download
    total_processed += current_len

    print(f"--> 本批次POI_WAIMAI需下载图片: {batch_need_download}, 当前累计需下载图片: {total_need_download}/{total_processed}")

print(f"最终统计：总数据 {total_processed} 条，POI_WAIMAI需下载图片 {total_need_download} 条。")