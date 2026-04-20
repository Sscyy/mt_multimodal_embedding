import torch
import torch.distributed as dist
from model.load_model import load_qwen_vl_model
from dataset_func.loader import create_multimodal_dataloader
from trainer.distributed_mrl_trainer import DistributedMRLTrainer
from transformers import get_cosine_schedule_with_warmup
from runners.param import parse_args
import os
import glob
from utils.logger import setup_logger, close_logger
from utils.func import setup_seed
from datetime import timedelta

def get_model(args, local_rank, logger, is_main_process):

    logger.info("加载模型...")

    model, processor = load_qwen_vl_model(args)
    hidden_size = model.config.text_config.hidden_size
    
    model.cuda(local_rank)

    print(f"模型初始化完成 模型所在设备是 {next(model.parameters()).device}")
    
    if is_main_process:
        model_params = sum(p.numel() for p in model.parameters())
        logger.info(f"✓ 模型加载完成 (隐藏层维度: {hidden_size})")
        logger.info(f"  模型参数: {model_params:,}")
        logger.info(f"  模型设备: {next(model.parameters()).device}")
        

        max_nesting_dim = max(args.mrl_nesting_dims)
        if max_nesting_dim > hidden_size:
            logger.warning(f"⚠️  警告: 最大嵌套维度 {max_nesting_dim} 超过了模型 hidden_size {hidden_size}")
            logger.warning(f"  将自动裁剪 nesting_dims 到 hidden_size")
            args.mrl_nesting_dims = [d for d in args.mrl_nesting_dims if d <= hidden_size]

        logger.info(f"  MRL 嵌套维度: {args.mrl_nesting_dims}")
    
    return model, processor
        


def get_dataloader(args, processor, is_main_process, logger):

    train_files = glob.glob(args.dataset)

    if not train_files:
        raise ValueError(f"未找到训练数据: {args.dataset}")

    try:
        if is_main_process:
            logger.info("")

        train_dataloader = create_multimodal_dataloader(
            processor=processor,
            data_files=train_files,
            batch_size=args.train_batch_size,
            num_workers=args.num_workers_train,
            file_type="parquet",
            num_proc_map=30,
            shuffle=True,
            dataset_name="训练集",
            use_distributed=True
        )

        if is_main_process:
            logger.info(f"✓ 训练集 DataLoader 创建完成")

    except Exception as e:
        logger.error(f"✗ 训练集 DataLoader 创建失败: {e}")
        raise

    return train_dataloader
    

def main():
    args = parse_args()

    setup_seed(42)
    
    print(f"Debug: LOCAL_RANK={os.environ.get('LOCAL_RANK')}")

    #  分布式初始化 
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)

    if world_size > 1:
        print(f"[Rank {global_rank}] 初始化分布式 (device: cuda:{local_rank})...")
        dist.init_process_group(backend="nccl",
                                timeout=timedelta(minutes=1200), 
                                #init_method="env://"
                                )
        print(f"[Rank {global_rank}] ✓ 分布式初始化完成")


    is_main_process = (global_rank == 0)

    # 设置日志

    logger = setup_logger(
        log_dir=args.log_dir,
        name='training',
        exp_name='qwen3-vl-2B-instruct-distributed',
        batch_size=args.train_batch_size,
        learning_rate=args.learning_rate
    )

    
    logger.info("="*80)
    logger.info("分布式训练配置")
    logger.info(f"  World Size: {world_size}")
    logger.info(f"  Global Rank: {global_rank}")
    logger.info(f"  Local Rank: {local_rank}")
    logger.info("="*80)

    #  加载模型 

    model, processor = get_model(args, local_rank, logger, is_main_process)

    #  加载数据
    train_dataloader = get_dataloader(args, processor, is_main_process, logger)


    logger.info("配置优化器")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    # 计算总优化步数（考虑 GradCache 累积）
    num_update_steps_per_epoch = len(train_dataloader) // args.gc_num_steps
    total_steps = num_update_steps_per_epoch * args.num_epochs

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )

    if is_main_process:
        logger.info(f"✓ 优化器配置完成:")
        logger.info(f"  类型: AdamW")
        logger.info(f"  学习率: {args.learning_rate}")
        logger.info(f"  权重衰减: 0.01")
        logger.info(f"  总训练步数: {total_steps:,}")
        logger.info(f"  预热步数: {args.warmup_steps}")
        if args.ntp_loss_weight > 0:
            logger.info(f"  NTP Loss 权重: {args.ntp_loss_weight}")

    config = {
        'train_batch_size': args.train_batch_size,
        'gc_num_steps': args.gc_num_steps,
        'nesting_dims': args.mrl_nesting_dims,
        'temperature': args.temperature,
        'ntp_loss_weight': args.ntp_loss_weight,
        'log_interval': args.log_interval,
        'mixed_precision': args.mixed_precision,
        'bf16': True,
        'max_grad_norm': 1.0,
        'output_dir': args.output_dir,
    }

    if world_size > 1:
        if is_main_process:
            logger.info("")
            logger.info("同步所有进程，准备开始训练")
        dist.barrier()
        if is_main_process:
            logger.info("✓ 所有进程同步完成，开始训练")

    if is_main_process:
        logger.info("创建分布式训练器...")
    
    trainer = DistributedMRLTrainer(
        model=model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        local_rank=local_rank,
    )


    logger.info("✓ 分布式训练器初始化完成")
    logger.info("="*80)
    logger.info("开始分布式训练")

    try:
        trainer.train(num_epochs=args.num_epochs)
    finally:
        trainer.cleanup()

    if is_main_process:
        logger.info("")
        logger.info("="*80)
        logger.info("训练成功完成")
        logger.info("="*80)
        logger.info('训练结束，关闭日志系统')
        close_logger('training')


if __name__ == "__main__":
    main()