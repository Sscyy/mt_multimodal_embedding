import os
import torch
import deepspeed
from model.load_model import load_qwen_vl_model
from dataset_func.loader import create_multimodal_dataloader
from trainer.deepspeed_mrl_trainer import DeepSpeedMRLTrainer
from runners.param import parse_args
import glob
import json
from utils.logger import setup_logger, close_logger
from evaluator.recall_evaluator import RecallEvaluator


def main():
    args = parse_args()

    # ============ DeepSpeed 环境变量 ============
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    print('先初始化一下，测试是否卡在这')
    deepspeed.init_distributed()
    print('没卡住，success')

    is_main_process = (global_rank == 0)


    logger = setup_logger(
        log_dir=args.log_dir,
        name='training',
        exp_name='qwen3-vl-2B-instruct-deepspeed',
        batch_size=args.train_batch_size,
        learning_rate=args.learning_rate
    )

    if is_main_process:
        logger.info("="*80)
        logger.info("DeepSpeed 分布式训练配置")
        logger.info(f"  World Size: {world_size}")
        logger.info(f"  Global Rank: {global_rank}")
        logger.info(f"  Local Rank: {local_rank}")
        logger.info(f"  Device: {device}")
        logger.info("="*80)

    if is_main_process:
        logger.info("加载模型...")

    try:
        model, processor = load_qwen_vl_model(args)
        hidden_size = model.config.text_config.hidden_size

        # 不需要手动移到设备，DeepSpeed 会处理
        if is_main_process:
            model_params = sum(p.numel() for p in model.parameters())
            logger.info(f"✓ 模型加载完成 (隐藏层维度: {hidden_size})")
            logger.info(f"  模型参数: {model_params:,}")

            # 验证 nesting_dims
            max_nesting_dim = max(args.mrl_nesting_dims)
            if max_nesting_dim > hidden_size:
                logger.warning(f"⚠️  警告: 最大嵌套维度 {max_nesting_dim} 超过了模型 hidden_size {hidden_size}")
                logger.warning(f"  将自动裁剪 nesting_dims 到 hidden_size")
                args.mrl_nesting_dims = [d for d in args.mrl_nesting_dims if d <= hidden_size]

            logger.info(f"  MRL 嵌套维度: {args.mrl_nesting_dims}")

    except Exception as e:
        logger.error(f"✗ [Rank {global_rank}] 模型加载失败: {e}")
        raise

    # ============ 数据加载 (所有进程都需要创建 DataLoader) ============
    train_files = glob.glob(args.dataset)
    eval_files = glob.glob(args.eval_dataset)

    if not train_files:
        raise ValueError(f"未找到训练数据: {args.dataset}")

    if is_main_process:
        logger.info("")
        logger.info("创建训练集 DataLoader...")

    try:
        train_dataloader = create_multimodal_dataloader(
            processor=processor,
            data_files=train_files,
            batch_size=args.train_batch_size,
            num_workers=args.num_workers_train,
            file_type="parquet",
            num_proc_map=4,
            shuffle=True,
            dataset_name=f"训练集 (Rank {global_rank})",
            use_distributed=True
        )

        if is_main_process:
            logger.info(f"✓ 训练集 DataLoader 创建完成")

    except Exception as e:
        logger.error(f"✗ [Rank {global_rank}] 训练集 DataLoader 创建失败: {e}")
        raise

    eval_dataloader = None
    evaluator = None

    # 评估集只在主进程创建
    if eval_files and is_main_process:
        try:
            eval_dataloader = create_multimodal_dataloader(
                processor=processor,
                data_files=eval_files,
                batch_size=args.test_batch_size,
                num_workers=args.num_workers_test,
                file_type="parquet",
                num_proc_map=4,
                shuffle=False,
                dataset_name="评测集",
                use_distributed=False
            )
            logger.info(f"✓ 评测集 DataLoader 创建完成")

            evaluator = RecallEvaluator(
                nesting_dims=args.mrl_nesting_dims,
                k_values=[1, 5, 10]
            )
            logger.info(f"✓ 评估器创建完成")

        except Exception as e:
            logger.error(f"✗ 评测集 DataLoader 创建失败: {e}")
            raise

    ds_config_path = args.deepspeed_config if hasattr(args, 'deepspeed_config') else "ds_config.json"

    with open(ds_config_path, 'r') as f:
        ds_config = json.load(f)

    # 更新自动参数
    total_steps = len(train_dataloader) * args.num_epochs

    ds_config['train_micro_batch_size_per_gpu'] = args.train_batch_size
    ds_config['train_batch_size'] = args.train_batch_size * world_size

    # 更新优化器和调度器参数
    if 'optimizer' in ds_config and 'params' in ds_config['optimizer']:
        ds_config['optimizer']['params']['lr'] = args.learning_rate

    if 'scheduler' in ds_config and 'params' in ds_config['scheduler']:
        ds_config['scheduler']['params']['total_num_steps'] = total_steps
        ds_config['scheduler']['params']['warmup_num_steps'] = args.warmup_steps
        ds_config['scheduler']['params']['warmup_max_lr'] = args.learning_rate

    if is_main_process:
        logger.info("")
        logger.info(f"✓ DeepSpeed 配置加载完成:")
        logger.info(f"  配置文件: {ds_config_path}")
        logger.info(f"  Micro Batch Size (per GPU): {args.train_batch_size}")
        logger.info(f"  有效 Batch Size: {args.train_batch_size * world_size}")
        logger.info(f"  学习率: {args.learning_rate}")
        logger.info(f"  总训练步数: {total_steps:,}")
        logger.info(f"  预热步数: {args.warmup_steps}")
        logger.info(f"  ZeRO Stage: {ds_config.get('zero_optimization', {}).get('stage', 'N/A')}")

    config = {
        'train_batch_size': args.train_batch_size,
        'nesting_dims': args.mrl_nesting_dims,
        'temperature': args.temperature,
        'log_interval': args.log_interval,
        'save_interval': args.save_interval,
        'eval_interval': 0.1,
        'output_dir': args.output_dir,
        'log_dir': args.log_dir
    }

    if is_main_process:
        logger.info("")
        logger.info("创建 DeepSpeed 训练器...")

    trainer = DeepSpeedMRLTrainer(
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader if is_main_process else None,
        config=config,
        ds_config=ds_config,
        evaluator=evaluator if is_main_process else None,
        local_rank=local_rank
    )

    if is_main_process:
        logger.info("✓ DeepSpeed 训练器初始化完成")
        logger.info("="*80)
        logger.info("开始 DeepSpeed 分布式训练")

    try:
        trainer.train(num_epochs=args.num_epochs)
    except Exception as e:
        if is_main_process:
            logger.error(f"训练失败: {e}")
        raise

    if is_main_process:
        logger.info("")
        logger.info("="*80)
        logger.info("训练成功完成")
        logger.info("="*80)
        logger.info('训练结束，关闭日志系统')
        close_logger('training')


if __name__ == "__main__":
    main()
