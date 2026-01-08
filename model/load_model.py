import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model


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
