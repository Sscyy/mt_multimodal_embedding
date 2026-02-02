from openai import OpenAI
from glob import glob
import pandas as pd
import os
import logging
from PIL import Image
import requests
from requests.adapters import Retry
from io import BytesIO
import pickle
from concurrent.futures import ThreadPoolExecutor
import datetime
from py4j.java_gateway import java_import
from datetime import datetime, timedelta
import base64
import mimetypes
import io
import re
import openai
import sys
import multiprocessing
from tqdm.notebook import tqdm
import json
from openai import AsyncOpenAI
import glob
import random
from jinja2 import Template
from functools import partial
import logging
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed


def read_file_json_lines(file):
    result = []
    with open(file,'r') as f:
        for line in f:
            dict_ = json.loads(line)
            if len(dict_) > 0:
                result.append(dict_)
    return result

def read_parquet_file(file_path):
    try:
        # 方法1：使用 pandas（简单）
        df = pd.read_parquet(file_path)
        # 转换为字典列表
        records = df.to_dict('records')
        return records

    except Exception as e:
        print(f"读取 Parquet 文件失败: {file_path}, 错误: {e}")
        return []
    
local_path_preffix="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/huoshijie/mm_pretrain/sample"
mode="predict"

def hashCodeVal(value,input_bucket):
    bucket = int(value % input_bucket)
    if bucket < 0:
        return bucket + input_bucket
    else:
        return bucket

def getViewPath(pk,product_type,url):
    
    file_id = url.split("/")[-1].split(".")[0]
    
    hash_code_val = 999 # 异常pk直接保存到999桶号
    if pk.isdigit():
        hash_code_val = hashCodeVal(int(pk),10000) # 新增一级桶号
        
    crop_file_name = f"{pk}_{file_id}.jpg"
    view_path = f"{local_path_preffix}/picture/guess_cover_image/{product_type}/{hash_code_val}"
    os.makedirs(view_path, exist_ok=True)
    view_file = f"{view_path}/{crop_file_name}"
    
    return view_file

def urlReplace(url):
    
    if 'w.h/' in url: # 剔除w.h/的特殊字符
        url = url.replace("w.h/","")
    
    if 'download-image.sankuai.com' in url:
        return url
    
    elif not url.startswith('http'):
       # 是上海UGC的短码url, 先转化为内网url
        return 'http://download-image.sankuai.com/ugcpic/' + url

    elif 'meituan.net' in url:
        https_pat = re.compile("^https:")
        url = re.sub(https_pat, "http:", url)
        pat = re.compile("[^/]+.meituan.net")
        return re.sub(pat, "download-image.sankuai.com", url)
    
    elif 'p.vip.sankuai.com' in url:
        https_pat = re.compile("^https:")
        url = re.sub(https_pat, "http:", url)
        pat = re.compile("p.vip.sankuai.com")
        return re.sub(pat, "download-image.sankuai.com", url)

    elif 'mtmos.com' in url:
        pat = re.compile("mtmos.com")
        return re.sub(pat, "mss.vip.sankuai.com", url)
    
    elif 'mss.sankuai.com' in url:
        pat = re.compile("mss.sankuai.com")
        return re.sub(pat, "mss.vip.sankuai.com", url)

    elif 's3plus.sankuai.com' in url:
        pat = re.compile("s3plus.sankuai.com")
        return re.sub(pat, "s3plus.vip.sankuai.com", url)
    
    elif 'mss-shon.sankuai.com' in url:
        pat = re.compile("mss-shon.sankuai.com")
        return re.sub(pat, "mss-shon.vip.sankuai.com", url)

    elif 'sankuai.com' in url:
        https_pat = re.compile("^https:")
        url = re.sub(https_pat, "http:", url)
        pat = re.compile("[^/]+.sankuai.com")
        return re.sub(pat, "download-image.sankuai.com", url)
    else:
        return url
    
    return url

def retryDownload(session,url):
    retry_download = 15
    retry_times = 0
    img_data = None

    if 'qcloud.dpfile.com' in url:
        return img_data

    for i in range(retry_download):
        retry_times += 1
        try:
            resp = session.get(url, timeout=10)
            if len(resp.content) < 1000:
                # logging.warning(f"内容过小: {len(resp.content)} bytes, 跳过.url:{url}")
                # logging.warning(f"Status Code: {resp.status_code}, URL: {url}")
                continue
            img_data = BytesIO(resp.content)
        except Exception as e:
            logging.error(f'第{retry_times}下载图片失败：{url},原因：{str(e)}')
            continue
        break
    return img_data

def downloadImageData(url):
    url = urlReplace(url)
    session = requests.Session()
    img_data = None
    try:
        img_data = retryDownload(session,url)
    except Exception as e:
         return None
    return img_data

def existsImage(key):
    
    try:
        if os.path.exists(key):
            return 1
        else:
            return 0
    except Exception as e:
        print(e)
        return 0

def downloadImage(pk,product_type,url):

    if pk is None or product_type is None or url is None:
        return 0
    
    views_put_path  = getViewPath(pk,product_type,url)

    if existsImage(views_put_path) == 1: # existed no download
        return 1
    
    img_data = downloadImageData(url)  #  先下载流文件

    if img_data is None:
        return 0
    
    try:
        img = Image.open(img_data) # 打开图片
        processed_img = img.convert("RGB")
        width, height = processed_img.size
        
        if width > 448 and height > 448:
            processed_img = processed_img.resize((448,448))
        
        processed_img.save(views_put_path, "JPEG", quality=90)
        
    except Exception as e:
        return 0
    
    return existsImage(views_put_path)
