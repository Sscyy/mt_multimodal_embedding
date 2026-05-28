import torch
import torch.distributed as dist
import os
import glob
import argparse
from datetime import timedelta
from transformers import get_cosine_schedule_with_warmup

from model.load_qwen3vl_emb_model import load_qwen3vl_emb_model
from dataset_func.i2i_loader import create_i2i_dataloader
from trainer.qwen3vl_emb_trainer import Qwen3VLEmbI2ITrainer
from utils.logger import setup_logger, close_logger
from utils.func import setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL-Embedding I2I 对比学习微调")

    parser.add_argument("--pretrain_model_path", type=str, required=True)
    parser.add_argument("--dataset",    type=str, required=True, help="训练数据 glob 路径，如 /path/*.parquet")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--log_dir",    type=str, default="./logs")

    parser.add_argument("--num_epochs",       type=int,   default=3)
    parser.add_argument("--train_batch_size", type=int,   default=8)
    parser.add_argument("--gc_num_steps",     type=int,   default=1,    help="GradCache 累积 mini-batch 数")
    parser.add_argument("--num_workers",      type=int,   default=8)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="断点续训：epoch checkpoint 目录路径，包含 LoRA 权重和 training_state.pt")
    parser.add_argument("--save_steps", type=int, default=0,
                        help="每隔多少 optimizer step 保存一次 step checkpoint，0 表示不保存")

    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_steps",  type=int,   default=100)

    parser.add_argument("--mrl_nesting_dims", type=int, nargs='+', default=[512, 1024, 2048],
                        help="MRL 嵌套维度列表，末尾应与模型 hidden_size 一致（2B→2048）")
    parser.add_argument("--temperature",  type=float, default=0.07)
    parser.add_argument("--log_interval", type=int,   default=10)
    parser.add_argument("--mixed_precision",            action="store_true", default=True)
    parser.add_argument("--use_gradient_checkpointing", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None, help="限制训练样本数，调试用")

    return parser.parse_args()


def main():
    args = parse_args()
    setup_seed(42)

    local_rank  = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size  = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)

    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=1200))

    is_main = (global_rank == 0)

    logger = setup_logger(
        log_dir=args.log_dir,
        name='training',
        exp_name='qwen3vl-emb-2B-i2i',
        batch_size=args.train_batch_size,
        learning_rate=args.learning_rate,
    )

    logger.info("="*60)
    logger.info("Qwen3-VL-Embedding I2I 训练配置")
    logger.info(f"  World Size: {world_size}, Global Rank: {global_rank}, Local Rank: {local_rank}")
    logger.info(f"  Model: {args.pretrain_model_path}")
    logger.info(f"  Dataset: {args.dataset}")
    logger.info(f"  Batch Size: {args.train_batch_size}, GradCache Steps: {args.gc_num_steps}")
    logger.info(f"  MRL dims: {args.mrl_nesting_dims}, Temperature: {args.temperature}")
    logger.info(f"  Resume: {args.resume_from_checkpoint}")
    logger.info("="*60)

    # ── 断点续训：加载训练状态 ──
    resume_state = None
    start_epoch  = 0
    start_global_step = 0
    if args.resume_from_checkpoint:
        state_path = os.path.join(args.resume_from_checkpoint, 'training_state.pt')
        if not os.path.exists(state_path):
            raise FileNotFoundError(f"training_state.pt 不存在: {state_path}")
        resume_state = torch.load(state_path, map_location='cpu')
        start_epoch       = resume_state['epoch'] + 1   # 从下一个 epoch 开始
        start_global_step = resume_state['global_step']
        logger.info(f"续训状态: 从 epoch={start_epoch}, global_step={start_global_step} 继续")

    # ── 模型 ──
    # 续训时把 resume checkpoint 目录作为 pretrain_model_path 加载已有 LoRA 权重
    if args.resume_from_checkpoint:
        args.pretrain_model_path = args.resume_from_checkpoint
    model, processor = load_qwen3vl_emb_model(args)
    hidden_size = model.config.text_config.hidden_size

    args.mrl_nesting_dims = [d for d in args.mrl_nesting_dims if d <= hidden_size]
    logger.info(f"有效 MRL dims（裁剪后）: {args.mrl_nesting_dims}")

    model.cuda(local_rank)

    # ── 数据 ──
    data_files = glob.glob(args.dataset)
    if not data_files:
        raise ValueError(f"未找到训练数据: {args.dataset}")
    logger.info(f"找到 {len(data_files)} 个训练文件")

    train_dataloader = create_i2i_dataloader(
        processor=processor,
        data_files=data_files,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        use_distributed=(world_size > 1),
        max_samples=args.max_samples,
        epoch=start_epoch,
        # epoch 级续训直接从下一 epoch 开始，不需要跳过数据
        skip_steps=0,
    )

    # ── 优化器 & 调度器 ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    num_update_steps_per_epoch = len(train_dataloader) // max(args.gc_num_steps, 1)
    total_steps = num_update_steps_per_epoch * args.num_epochs

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
    )

    # 恢复 optimizer / scheduler 状态
    if resume_state is not None:
        optimizer.load_state_dict(resume_state['optimizer_state_dict'])
        if resume_state.get('scheduler_state_dict') and scheduler is not None:
            scheduler.load_state_dict(resume_state['scheduler_state_dict'])
        logger.info("✓ optimizer / scheduler 状态已恢复")

    logger.info(f"总训练步数: {total_steps:,}, 预热步数: {args.warmup_steps}")

    config = {
        'train_batch_size':  args.train_batch_size,
        'gc_num_steps':      args.gc_num_steps,
        'nesting_dims':      args.mrl_nesting_dims,
        'temperature':       args.temperature,
        'log_interval':      args.log_interval,
        'mixed_precision':   args.mixed_precision,
        'bf16':              True,
        'max_grad_norm':     1.0,
        'output_dir':        args.output_dir,
        'save_steps':        args.save_steps,
        'start_global_step': start_global_step,
    }

    if world_size > 1:
        dist.barrier()

    # ── Trainer ──
    trainer = Qwen3VLEmbI2ITrainer(
        model=model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        local_rank=local_rank,
    )

    try:
        trainer.train(num_epochs=args.num_epochs, start_epoch=start_epoch)
    finally:
        trainer.cleanup()

    if is_main:
        logger.info("训练完成")
        close_logger('training')


if __name__ == "__main__":
    main()
