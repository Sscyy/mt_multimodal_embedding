import torch
from model.load_model import load_qwen_vl_model
from model.mrl_head import MRLHead
from dataset_func.loader import create_multimodal_dataloader
from trainer.mrl_contrastive_trainer import MRLContrastiveTrainer
from transformers import get_linear_schedule_with_warmup
from runners.param import parse_args

from utils.logger import setup_logger, close_logger
from evaluator.recall_evaluator import RecallEvaluator


def main():
    args = parse_args()
    
    logger = setup_logger(
        log_dir=args.log_dir,
        name='training',
        exp_name='qwen3-vl-2B-instruct',  # 📌 实验名称
        batch_size=args.train_batch_size,  # 📌 batch size
        learning_rate=args.learning_rate  # 📌 学习率
    )

    try:
        logger.info(f"  - GPU 数量: {torch.cuda.device_count()}")
        logger.info(f"  - GPU 型号: {torch.cuda.get_device_name(0)}")
        logger.info(f"  - GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    except Exception as e:
        logger.error(f"✗ GPU 信息获取失败: {e}")
        raise

    try:
        model, processor = load_qwen_vl_model(args)
        hidden_size = model.config.text_config.hidden_size
        logger.info(f"✓ 模型加载完成 (隐藏层维度: {hidden_size})")
    except Exception as e:
        logger.error(f"✗ 模型加载失败: {e}")
        raise
    
    # 创建 MRL Head
    try:
        mrl_head = MRLHead(
            input_dim=hidden_size,
            output_dim=args.mrl_output_dim
        ).cuda()

        mrl_params = sum(p.numel() for p in mrl_head.parameters())
        logger.info(f"✓ MRL Head 创建完成 ({hidden_size} → {args.mrl_output_dim})")
        logger.info(f"  MRL 参数量: {mrl_params:,} ({mrl_params/1e6:.2f}M)")
        logger.info(f"  嵌套维度: {args.mrl_nesting_dims}")
    except Exception as e:
        logger.error(f"✗ MRL Head 创建失败: {e}")
        raise
    
    # 创建 DataLoader
    try:
        train_dataloader, eval_dataloader = create_multimodal_dataloader(
            processor=processor,
            data_files=[args.dataset],
            file_type="parquet",
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.test_batch_size,
            train_ratio=50/51,  # 训练:测试 = 50:1
            num_workers_train=args.num_workers_train,
            num_workers_eval=args.num_workers_test,
            seed=42
        )
        logger.info(f"✓ DataLoader 创建完成")
    except Exception as e:
        logger.error(f"✗ DataLoader 创建失败: {e}")
        raise

    evaluator = RecallEvaluator(
        nesting_dims=args.mrl_nesting_dims,
        k_values=[1, 5, 10, 20]
    )

    # 创建优化器 (包含 model 和 mrl_head)
    params = list(model.parameters()) + list(mrl_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    
    total_steps = len(train_dataloader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )
    logger.info(f"✓ 优化器配置完成:")
    logger.info(f"  类型: AdamW")
    logger.info(f"  学习率: {args.learning_rate}")
    logger.info(f"  权重衰减: 0.01")
    logger.info(f"  总训练步数: {total_steps:,}")
    logger.info(f"  预热步数: {args.warmup_steps}")

    print(f"✓ 优化器配置完成 (总步数: {total_steps})")
    
    # 创建训练器
    trainer = MRLContrastiveTrainer(
        model=model,
        mrl_head=mrl_head,
        dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        nesting_dims=args.mrl_nesting_dims,
        temperature=args.temperature,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        mixed_precision=args.mixed_precision,
        evaluator=evaluator,
        eval_dataloader=eval_dataloader,
        eval_interval=0.1,
    )
    print("✓ 训练器初始化完成")
    
    # 开始训练
    print('开始训练')
    logger.info('开始训练')
    trainer.train(num_epochs=args.num_epochs)
    logger.info("训练成功完成")

    logger.info('训练结束，关闭日志系统')
    close_logger('training')

if __name__ == "__main__":
    main()