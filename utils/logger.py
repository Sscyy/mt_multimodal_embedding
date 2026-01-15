import logging
import os
from datetime import datetime
import torch.distributed as dist


def setup_logger(
    log_dir='./logs',
    name='training',
    exp_name=None,  # 📌 实验名称
    batch_size=None,  # 📌 batch size
    learning_rate=None,  # 📌 学习率
):
    
    # 📌 分布式训练支持
    rank = -1
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
    
    if rank in [-1, 0]:
        try:
            os.makedirs(log_dir, exist_ok=True)
        except Exception as e:
            print(f"[ERROR] Rank {rank} 无法创建日志目录 {log_dir}: {e}")
            raise
    
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    
    # 📌 构造文件名: exp_name_bs{batch_size}_lr{learning_rate}_{timestamp}.log
    timestamp = datetime.now().strftime("%Y%m%d_%H:%M:%S")
    
    filename_parts = []
    
    if exp_name:
        filename_parts.append(exp_name)
    else:
        filename_parts.append(name)
    
    if batch_size is not None:
        filename_parts.append(f'bs:{batch_size}')
    
    if learning_rate is not None:
        # 格式化学习率: 2e-5 → lr2e-05
        lr_str = f'{learning_rate:.0e}'.replace('e-0', 'e-').replace('e+0', 'e+')
        filename_parts.append(f'lr:{lr_str}')
    
    # 时间戳
    filename_parts.append(timestamp)
    
    # 拼接文件名
    log_filename = '_'.join(filename_parts) + '.log'
    log_file = os.path.join(log_dir, log_filename)
    
    # 创建 logger
    logger = logging.getLogger(name)
    
    # 避免重复添加 handler
    if logger.handlers:
        return logger
    
    # 设置日志级别为 INFO
    logger.setLevel(logging.INFO)
    # handler
    file_fmt = f"[%(asctime)s] [Rank {rank}] [%(levelname)s] %(message)s"
    file_datefmt = "%Y-%m-%d %H:%M:%S"
    file_formatter = logging.Formatter(file_fmt, file_datefmt)
    
    # 📌 只有主进程写日志文件
    try:
        if rank in [-1, 0]:
            # === 主进程配置 (全记录 + 屏幕输出) ===
            
            # A. 写文件 (INFO 级别)
            fh = logging.FileHandler(log_file, encoding='utf-8')
            fh.setLevel(logging.INFO)
            fh.setFormatter(file_formatter)
            logger.addHandler(fh)

            logger.info(f"日志初始化完成 (Rank {rank})")
            logger.info(f"日志文件路径: {log_file}")
        else:
            fh = logging.FileHandler(log_file, encoding='utf-8')
            fh.setLevel(logging.ERROR) 
            fh.setFormatter(file_formatter)
            logger.addHandler(fh)
    except Exception as e:
        print(f"[ERROR] 无法创建日志 Handler: {e}")

    
    return logger


def close_logger(name='training'):

    logger = logging.getLogger(name)
    handlers = logger.handlers[:]
    for handler in handlers:
        handler.close()
        logger.removeHandler(handler)