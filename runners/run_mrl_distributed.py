import torch
import torch.distributed as dist
from model.load_model import load_qwen_vl_model
from dataset_func.loader import create_multimodal_dataloader
from trainer.distributed_mrl_trainer import DistributedMRLTrainer
from transformers import get_linear_schedule_with_warmup
from runners.param import parse_args
import os
import glob
from utils.logger import setup_logger, close_logger
from evaluator.recall_evaluator import RecallEvaluator
import datetime

def main():
    args = parse_args()

    # ============ 分布式初始化 ============
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    
    if world_size > 1:
        print(f"[Rank {global_rank}] 初始化分布式 (device: cuda:{local_rank})...")
        dist.init_process_group(
            backend="nccl",
            world_size=world_size,
            timeout=datetime.timedelta(seconds=30),
            rank=global_rank,
            device_id=device
        )
        print(f"[Rank {global_rank}] ✓ 分布式初始化完成")
    
    is_main_process = (global_rank == 0)
    
    # ============ 设置日志 ============
    if is_main_process:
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
        logger.info(f"  Device: {device}")
        logger.info("="*80)

    # ============ 加载模型 ============
    try:
        if is_main_process:
            logger.info("加载模型...")
        
        model, processor = load_qwen_vl_model(args)
        hidden_size = model.config.text_config.hidden_size
        
        model = model.to(device)

        print(f"霍士杰 模型初始化完成 模型所在设备是 {next(model.parameters()).device}")
        
        if is_main_process:
            model_params = sum(p.numel() for p in model.parameters())
            logger.info(f"✓ 模型加载完成 (隐藏层维度: {hidden_size})")
            logger.info(f"  模型参数: {model_params:,}")
            logger.info(f"  模型设备: {next(model.parameters()).device}")
            
            # 验证 nesting_dims
            max_nesting_dim = max(args.mrl_nesting_dims)
            if max_nesting_dim > hidden_size:
                logger.warning(f"⚠️  警告: 最大嵌套维度 {max_nesting_dim} 超过了模型 hidden_size {hidden_size}")
                logger.warning(f"  将自动裁剪 nesting_dims 到 hidden_size")
                args.mrl_nesting_dims = [d for d in args.mrl_nesting_dims if d <= hidden_size]

            logger.info(f"  MRL 嵌套维度: {args.mrl_nesting_dims}")
        
    except Exception as e:
        if is_main_process:
            logger.error(f"✗ 模型加载失败: {e}")
        raise

    train_files = glob.glob(args.dataset)
    eval_files = glob.glob(args.eval_dataset)
    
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
            num_proc_map=8,
            shuffle=True,
            dataset_name="训练集",
            use_distributed=True
        )
        
        if is_main_process:
            logger.info(f"✓ 训练集 DataLoader 创建完成")
            
    except Exception as e:
        if is_main_process:
            logger.error(f"✗ 训练集 DataLoader 创建失败: {e}")
        raise

    eval_dataloader = None
    evaluator = None
    
    if eval_files:
        try:
            eval_dataloader = create_multimodal_dataloader(
                processor=processor,
                data_files=eval_files,
                batch_size=args.test_batch_size,
                num_workers=args.num_workers_test,
                file_type="parquet",
                num_proc_map=8,
                shuffle=False,
                dataset_name="评测集",
                use_distributed=False
            )
            if is_main_process:
                logger.info(f"✓ 评测集 DataLoader 创建完成")

            evaluator = RecallEvaluator(
                nesting_dims=args.mrl_nesting_dims,
                k_values=[1, 5, 10]
            )
            if is_main_process:
                logger.info(f"✓ 评估器创建完成")
            
        except Exception as e:
            if is_main_process:
                logger.error(f"✗ 评测集 DataLoader 创建失败: {e}")
            raise

    if is_main_process:
        logger.info("配置优化器")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    total_steps = len(train_dataloader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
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

    config = {
        'train_batch_size': args.train_batch_size,
        'nesting_dims': args.mrl_nesting_dims,
        'temperature': args.temperature,
        'log_interval': args.log_interval,
        'save_interval': args.save_interval,
        'eval_interval': 0.1,
        'mixed_precision': args.mixed_precision,
        'bf16': True,
        'max_grad_norm': 1.0,
        'find_unused_parameters': False,
        'output_dir': args.output_dir,
        'log_dir': args.log_dir
    }

    print(f"霍士杰 测试dist.barrier()之前 {local_rank}")

    if world_size > 1:
        if is_main_process:
            logger.info("")
            logger.info("同步所有进程")
        dist.barrier()
        if is_main_process:
            logger.info("✓ 同步完成")

    if is_main_process:
        logger.info("创建分布式训练器...")

    print(f"霍士杰 测试一下是不是所有的卡都进入了 DistributedMRLTrainer {local_rank}")
    
    trainer = DistributedMRLTrainer(
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader if is_main_process else None,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        evaluator=evaluator if is_main_process else None,
        local_rank=local_rank
    )

    if is_main_process:
        logger.info("✓ 分布式训练器初始化完成")

    if is_main_process:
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