import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--pretrain_model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--log_dir", type=str, default="./logs")
    
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=8)

    parser.add_argument("--test_batch_size", type=int, default=200) 
    parser.add_argument("--num_workers_train", type=int, default=10)
    parser.add_argument("--num_workers_test", type=int, default=16)

    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    
    # MRL 参数
    parser.add_argument("--mrl_output_dim", type=int, default=1024, help="MRL Head 输出维度")
    parser.add_argument("--mrl_nesting_dims", type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--temperature", type=float, default=0.07)
    
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--mixed_precision", action="store_true")
    
    return parser.parse_args()