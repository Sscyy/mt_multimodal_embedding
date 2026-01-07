# runners/run_contrastive.py

import torch
from model.load_model import load_qwen_vl_model
from dataset_func.loader import create_multimodal_dataloader
from image_text_contrastive.image_text_contrastive_trainer import ContrastiveTrainer
from transformers import get_linear_schedule_with_warmup
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--pretrain_model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--log_dir", type=str, default="./logs")
    
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.07)
    
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--mixed_precision", action="store_true")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 加载模型
    print("\n加载模型...")
    model, processor = load_qwen_vl_model(args)
    print("✓ 模型加载完成")
    
    # 创建 DataLoader
    print("\n创建 DataLoader...")
    dataloader = create_multimodal_dataloader(
        processor=processor,
        data_files=[args.dataset],
        batch_size=args.batch_size,
        num_workers=0
    )
    print(f"✓ DataLoader 创建完成 (样本数: {len(dataloader.dataset)})")
    
    # 创建优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    total_steps = len(dataloader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )
    print(f"✓ 优化器配置完成 (总步数: {total_steps})")
    
    # 创建训练器
    trainer = ContrastiveTrainer(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        temperature=args.temperature,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        mixed_precision=args.mixed_precision
    )
    print("✓ 训练器初始化完成")
    
    # 开始训练
    print("\n"+"="*80)
    print('开始训练')
    trainer.train(num_epochs=args.num_epochs)


if __name__ == "__main__":
    main()