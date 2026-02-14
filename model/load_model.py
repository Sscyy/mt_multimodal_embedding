import torch
import logging
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType

logger = logging.getLogger('training')


def load_qwen_vl_model(args):
    logging.info('开始加载 Qwen3-VL 模型')

    processor = AutoProcessor.from_pretrained(args.pretrain_model_path, min_pixels=256*28*28, max_pixels=1280*28*28)  # 待处理

    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.pretrain_model_path,
                dtype=torch.bfloat16
        )

        logger.info(f"  - 隐藏层维度: {model.config.text_config.hidden_size}")
        logger.info(f"  - 数据类型: {next(model.parameters()).dtype}")
        logger.info(f"  - 模型设备: {next(model.parameters()).device}")

    except Exception as e:
        logger.error(f'模型加载失败：{e}')
        raise

    # --- 使用LoRA微调 ---
    peft_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", 'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM" 
    )

    try:
        model = get_peft_model(model, peft_config)

        # ✓ 启用梯度检查点
        if hasattr(args, 'use_gradient_checkpointing') and args.use_gradient_checkpointing:
            model.config.use_cache = False
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                logger.info("✓ 梯度检查点已启用")

        model.enable_input_require_grads()

        # 计算参数统计
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        trainable_percent = trainable_params / all_params * 100

        logger.info("参数统计:")
        logger.info(f"  - 可训练参数: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        logger.info(f"  - 总参数: {all_params:,} ({all_params/1e9:.2f}B)")
        logger.info(f"  - 可训练比例: {trainable_percent:.4f}%")

    except Exception as e:
        logger.error(f"✗ LoRA 应用失败: {e}")
        raise

    if hasattr(args, 'print_model_param') and args.print_model_param:
        model.print_trainable_parameters()

    return model, processor
