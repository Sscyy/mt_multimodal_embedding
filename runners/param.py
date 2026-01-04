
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
    # 可选参数示例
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
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    print("预训练模型路径:", args.pretrain_model_path)
    print("数据集路径:", args.data_path)
    print("输出目录:", args.output_dir)
    print("日志目录:", args.log_dir)