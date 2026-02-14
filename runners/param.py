import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--pretrain_model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, help="训练数据集路径")
    parser.add_argument("--eval_dataset", type=str, required=True, help="评测数据集路径")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--log_dir", type=str, default="./logs")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="从检查点恢复训练")
    
    # 随机数种子
    # parser.add_argument("--seed", type=int, default=42, help="随机数种子")

    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步数")

    parser.add_argument("--test_batch_size", type=int, default=200) 
    parser.add_argument("--num_workers_train", type=int, default=4)
    parser.add_argument("--num_workers_test", type=int, default=4)

    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    
    # MRL 参数
    parser.add_argument("--mrl_nesting_dims", type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--temperature", type=float, default=0.07)
    
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--mixed_precision", action="store_true")
    
    # 内存优化参数
    parser.add_argument("--use_gradient_checkpointing", action="store_true",help="启用梯度检查点")

    # 分布式训练参数
    # parser.add_argument("--local_rank", type=int, default=-1 ,help="local rank for distributed training")
    # parser.add_argument("--gpu_count",type=int,default=1,help="")
    # parser.add_argument('--dist_url', type=str, default="")

    #parser.add_argument("--deepspeed_config", type=str, default="ds_config.json", help="DeepSpeed 配置文件路径")

    return parser.parse_args()
