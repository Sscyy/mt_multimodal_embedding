import os
from concurrent.futures import ThreadPoolExecutor
from func import downloadImage, read_parquet_file, getViewPath, existsImage
from tqdm import tqdm

local_path_preffix="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/huoshijie/mm_pretrain/sample"
mode="predict"

dir_path = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/train_sample/20260128'
file_list = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.parquet')])

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def check_and_clean_sample(data):

    picture = data.get("picture", "")
    item_id = str(data.get("item_id", ""))
    feed_dtype = data.get('feed_dtype', "")

    if not picture or len(picture) == 0:
        return (0, 0, 0)  
    
    image_path = getViewPath(item_id, 'DEAL_GROUP', picture)
    image_exists = existsImage(image_path)
        
    # 情况1: feed_dtype 不是 DEAL_GROUP,但图片存在
    if feed_dtype != 'DEAL_GROUP' and image_exists == 1:
        try:
            os.remove(image_path)
            return (1, 0, 0)  # 删除成功
        except Exception as e:
            print(f"删除失败 {image_path}: {e}")
            return (0, 0, 0)

    # 情况2: feed_dtype 是 DEAL_GROUP,但图片不存在
    elif feed_dtype == 'DEAL_GROUP' and image_exists != 1:
        return (0, 1, 0)  # 需要下载

    # 情况3: feed_dtype 是 DEAL_GROUP,图片已存在
    elif feed_dtype == 'DEAL_GROUP' and image_exists == 1:
        return (0, 0, 1)  

    # 情况4: feed_dtype 不是 DEAL_GROUP,图片也不存在
    else:
        return (0, 0, 0)

print(f"数据目录: {dir_path}")
print(f"共 {len(file_list)} 个 parquet 文件")

total_deleted = 0
total_need_download = 0
total_correct_exists = 0
total_processed = 0

# 使用 chunks 批量处理
for file_group in tqdm(chunks(file_list, 10), desc="处理文件批次", total=(len(file_list) + 9) // 10):

    batch_datas = []
    for f in file_group:
        batch_datas.extend(read_parquet_file(f))
    
    current_len = len(batch_datas)

    # 使用线程池并行处理
    with ThreadPoolExecutor(max_workers=200) as executor:
        results = list(tqdm(
            executor.map(check_and_clean_sample, batch_datas),
            total=len(batch_datas),
            desc=f"处理记录",
            leave=False
        ))
    
    # 统计结果
    batch_deleted = sum(r[0] for r in results)
    batch_need_download = sum(r[1] for r in results)
    batch_correct_exists = sum(r[2] for r in results)

    total_deleted += batch_deleted
    total_need_download += batch_need_download
    total_correct_exists += batch_correct_exists
    total_processed += current_len
    
    print(f"\n批次统计:")
    print(f"  - 本批次处理: {current_len} 条")
    print(f"  - 删除错误图片: {batch_deleted}")
    print(f"  - 需要下载: {batch_need_download}")
    print(f"  - 已存在正确图片: {batch_correct_exists}")

print("最终统计:")
print(f"  总处理数据: {total_processed:,} 条")
print(f"  已删除错误图片: {total_deleted:,} 张")
print(f"  需要下载图片: {total_need_download:,} 张")
print(f"  已存在正确图片: {total_correct_exists:,} 张")
print(f"  完成率: {total_correct_exists / (total_correct_exists + total_need_download) * 100:.2f}%" if (total_correct_exists + total_need_download) > 0 else "  完成率: N/A")
