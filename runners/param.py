
# 用于命令行解析预训练模型路径和数据路径

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="参数配置")
    parser.add_argument(
        "--pretrain_model_path",
        type=str,
        required=True,
        help="预训练模型的路径"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="数据集的路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="输出目录"
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="./logs",
        help="日志目录"
    )
    parser.add_argument(
        "--print_model_param",
        action="store_true",
        help="是否打印模型参数量"
    )

    # ==================== MRL 相关参数 ====================
    parser.add_argument(
        "--use_mrl",
        action="store_true",
        help="是否使用 MRL (Matryoshka Representation Learning) 模块"
    )
    parser.add_argument(
        "--mrl_nesting_dims",
        type=int,
        nargs='+',
        default=[64, 128, 256, 512, 1024],
        help="MRL 嵌套维度列表，例如: --mrl_nesting_dims 64 128 256 512 1024"
    )
    parser.add_argument(
        "--mrl_temperature",
        type=float,
        default=0.05,
        help="MRL 对比学习的温度参数"
    )
    parser.add_argument(
        "--mrl_pooling_strategy",
        type=str,
        default="mean",
        choices=["mean", "last"],
        help="MRL 池化策略: 'mean' (平均池化) 或 'last' (最后一个token)"
    )

    # ==================== 训练参数 ====================
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="训练轮数"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="批次大小"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="学习率"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="梯度累积步数"
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="梯度裁剪阈值"
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=100,
        help="学习率预热步数"
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=10,
        help="日志打印间隔"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=1000,
        help="模型保存间隔"
    )
    parser.add_argument(
        "--mixed_precision",
        action="store_true",
        default=True,
        help="是否使用混合精度训练"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader 的工作进程数"
    )
    parser.add_argument(
        "--use_main_picture_only",
        action="store_true",
        default=True,
        help="是否只使用主图"
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    print("预训练模型路径:", args.pretrain_model_path)
    print("数据集路径:", args.dataset)
    print("输出目录:", args.output_dir)
    print("日志目录:", args.log_dir)   
    print("使用 MRL:", args.use_mrl)
    if args.use_mrl:
        print("嵌套维度:", args.mrl_nesting_dims)
        print("温度参数:", args.mrl_temperature)
        print("池化策略:", args.mrl_pooling_strategy)
