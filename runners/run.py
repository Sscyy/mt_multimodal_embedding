import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from PIL import Image
import os
from param import parse_args
from model.load_model import load_qwen_vl_model
from model.load_model import load_qwen_vl_model_with_mrl
from dataset_func.loader import create_multimodal_dataloader
from trainer import MultiModalTrainer


def main():

    args = parse_args()

    print(f"预训练模型路径: {args.pretrain_model_path}")
    print(f"数据集路径: {args.dataset}")
    print(f"输出目录: {args.output_dir}")
    print(f"日志目录: {args.log_dir}")
    print(f"\n训练配置:")
    print(f"  - Epochs: {args.num_epochs}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - Learning Rate: {args.learning_rate}")
    print(f"  - Gradient Accumulation Steps: {args.gradient_accumulation_steps}")
    print(f"  - Mixed Precision: {args.mixed_precision}")

    print(f"  - 启用 MRL: {args.use_mrl}")
    if args.use_mrl:
        print(f"  - 嵌套维度: {args.mrl_nesting_dims}")
        print(f"  - 温度参数: {args.mrl_temperature}")
        print(f"  - 池化策略: {args.mrl_pooling_strategy}")

    # 设置设备
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n使用设备: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU 数量: {torch.cuda.device_count()}")
        print(f"GPU 型号: {torch.cuda.get_device_name(0)}")

    # 加载模型和处理器
    print("\n正在加载模型")
    try:
        model, processor = load_qwen_vl_model_with_mrl(args)
    except Exception as e:
        print(f'模型加载失败:{e}')
        exit(1)
    print("✓ 模型加载完成")

    # 创建数据加载器
    print("\n正在创建数据加载器...")
    train_dataloader = create_multimodal_dataloader(
        processor=processor,
        data_files=[args.dataset],
        file_type="parquet",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_main_picture_only=args.use_main_picture_only
    )
    print(f"✓ 数据加载器创建完成，训练样本数: {len(train_dataloader.dataset)}")

    # 创建优化器
    print("\n正在配置优化器...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01
    )

    # 创建学习率调度器
    total_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )
    print(f"✓ 优化器配置完成")
    print(f"  - 总训练步数: {total_steps}")
    print(f"  - 预热步数: {args.warmup_steps}")

    # 创建训练器
    print("\n正在初始化训练器...")
    trainer = MultiModalTrainer(
        model=model,
        processor=processor,
        train_dataloader=train_dataloader,
        val_dataloader=None,  # 如果有验证集，可以在这里传入
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        mixed_precision=args.mixed_precision
    )
    print("✓ 训练器初始化完成")


    print("开始训练...")

    trainer.train(num_epochs=args.num_epochs)

    print("训练完成！")



if __name__ == "__main__":
    main()







