import torch
from model.load_model import load_qwen3_vl_model
from model.mrl_head import MRLHead
from dataset_func.loader import create_contrastive_dataloader
from trainer.mrl_contrastive_trainer import MRLContrastiveTrainer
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
    
    # MRL 参数
    parser.add_argument("--mrl_output_dim", type=int, default=1024, help="MRL Head 输出维度")
    parser.add_argument("--mrl_nesting_dims", type=int, nargs='+', default=[128, 256, 512, 1024])
    parser.add_argument("--temperature", type=float, default=0.07)
    
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--mixed_precision", action="store_true")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("="*80)
    print("MRL + 图文对比学习训练")
    print("="*80)
    
    # 加载模型
    print("\n加载模型...")
    model, processor = load_qwen3_vl_model(args)
    hidden_size = model.config.text_config.hidden_size
    print(f"✓ 模型加载完成 (隐藏层维度: {hidden_size})")
    
    # 创建 MRL Head
    print("\n创建 MRL Head...")
    mrl_head = MRLHead(
        input_dim=hidden_size,
        output_dim=args.mrl_output_dim
    ).cuda()
    print(f"✓ MRL Head 创建完成 ({hidden_size} → {args.mrl_output_dim})")
    print(f"  嵌套维度: {args.mrl_nesting_dims}")
    
    # 创建 DataLoader
    print("\n创建 DataLoader...")
    dataloader = create_contrastive_dataloader(
        processor=processor,
        data_files=[args.dataset],
        batch_size=args.batch_size,
        num_workers=0
    )
    print(f"✓ DataLoader 创建完成 (样本数: {len(dataloader.dataset)})")
    
    # 创建优化器 (包含 model 和 mrl_head)
    print("\n配置优化器...")
    params = list(model.parameters()) + list(mrl_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    
    total_steps = len(dataloader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )
    print(f"✓ 优化器配置完成 (总步数: {total_steps})")
    
    # 创建训练器
    print("\n初始化训练器...")
    trainer = MRLContrastiveTrainer(
        model=model,
        mrl_head=mrl_head,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        nesting_dims=args.mrl_nesting_dims,
        temperature=args.temperature,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        mixed_precision=args.mixed_precision
    )
    print("✓ 训练器初始化完成")
    
    # 开始训练
    print("\n"+"="*80)
    trainer.train(num_epochs=args.num_epochs)


if __name__ == "__main__":
    main()