
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
from .mrl_head import MRLHead, MRLWrapper



# ==========================================
# qwen 配置与模型加载
# ==========================================
def load_qwen_vl_model(args):

    # 加载 Processor
    processor = AutoProcessor.from_pretrained(args.pretrain_model_path, min_pixels=256*28*28, max_pixels=1280*28*28)  # 待处理

    # 加载模型 (使用 bfloat16 节省显存)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.pretrain_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        ) 
    
    # --- 使用LoRA微调 ---
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", 'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM" 
    )

    model = get_peft_model(model, peft_config)

    if hasattr(args, 'print_model_param') and args.print_model_param:
        # 打印模型参数量
        model.print_trainable_parameters()

    return model, processor
    
def load_qwen_vl_model_with_mrl(args):
    """
    加载带有 MRL 模块的 Qwen3-VL 模型
    Args:
        args: 参数配置，需要包含：
            - pretrain_model_path: 预训练模型路径
            - use_mrl: 是否使用 MRL 模块
            - mrl_nesting_dims: MRL 嵌套维度列表
            - mrl_temperature: MRL 温度参数
            - mrl_pooling_strategy: 池化策略 ('mean' 或 'last')
    """
    # 加载基础模型
    base_model, processor = load_qwen_vl_model(args)

    # 如果启用 MRL，包装模型
    if hasattr(args, 'use_mrl') and args.use_mrl:
        # 获取模型的隐藏层维度
        hidden_size = base_model.config.text_config.hidden_size

        # 获取 MRL 配置参数
        nesting_dims = getattr(args, 'mrl_nesting_dims', [64, 128, 256, 512, 1024])
        temperature = getattr(args, 'mrl_temperature', 0.05)
        pooling_strategy = getattr(args, 'mrl_pooling_strategy', 'mean')

        # 创建 MRL Head
        mrl_head = MRLHead(
            input_dim=hidden_size,
            nesting_dims=nesting_dims,
            temperature=temperature
        )

        # 包装模型
        model = MRLWrapper(
            base_model=base_model,
            mrl_head=mrl_head,
            pooling_strategy=pooling_strategy
        )

        print(f"✓ MRL 模块已启用")
        print(f"  - 隐藏层维度: {hidden_size}")
        print(f"  - 嵌套维度: {nesting_dims}")
        print(f"  - 温度参数: {temperature}")
        print(f"  - 池化策略: {pooling_strategy}")
    else:
        model = base_model
        print("✗ MRL 模块未启用")

    return model, processor
