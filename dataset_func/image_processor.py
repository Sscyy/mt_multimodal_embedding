import os
import logging
local_path_preffix="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/huoshijie/mm_pretrain/sample" 

def hashCodeVal(value,input_bucket):
    bucket = int(value % input_bucket)
    if bucket < 0:
        return bucket + input_bucket
    else:
        return bucket


def existsImage(key):
    try:
        if os.path.exists(key):
            return 1
        else:
            return 0
    except Exception as e:
        logging.error(f"检查图片存在性失败: {key}, 错误: {e}")
        return 0
    

def getViewPath(pk,product_type,url):
    pk = str(pk)
    file_id = url.split("/")[-1].split(".")[0]

    hash_code_val = 999 # 异常pk直接保存到999桶号
    if pk.isdigit():
        hash_code_val = hashCodeVal(int(pk),10000) # 新增一级桶号
        
    crop_file_name = f"{pk}_{file_id}.jpg"
    view_path = f"{local_path_preffix}/picture/guess_cover_image/{product_type}/{hash_code_val}"
    os.makedirs(view_path, exist_ok=True)
    view_file = f"{view_path}/{crop_file_name}"
    
    return view_file


