import torch
import logging
from dataclasses import dataclass
from typing import Optional
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel, Qwen3VLModel, Qwen3VLConfig
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.modeling_outputs import ModelOutput
from transformers.cache_utils import Cache
from peft import LoraConfig, get_peft_model

logger = logging.getLogger('training')


# ─────────────────────────────────────────────
# Qwen3VLForEmbedding：去掉 lm_head，直接输出 last_hidden_state
# 复用 github.com/QwenLM/Qwen3-VL-Embedding 官方实现
# ─────────────────────────────────────────────

@dataclass
class Qwen3VLForEmbeddingOutput(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    attention_mask: Optional[torch.Tensor] = None


class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    _checkpoint_conversion_mapping = {}
    accepts_loss_kwargs = False
    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def visual(self):
        return self.model.visual

    def forward(self,
                input_ids: torch.LongTensor = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_values: Optional[Cache] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None,
                pixel_values: Optional[torch.Tensor] = None,
                pixel_values_videos: Optional[torch.FloatTensor] = None,
                image_grid_thw: Optional[torch.LongTensor] = None,
                video_grid_thw: Optional[torch.LongTensor] = None,
                cache_position: Optional[torch.LongTensor] = None,
                **kwargs,
    ) -> Qwen3VLForEmbeddingOutput:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        return Qwen3VLForEmbeddingOutput(
            last_hidden_state=outputs.last_hidden_state,
            attention_mask=attention_mask,
        )


# ─────────────────────────────────────────────
# 模型加载入口
# ─────────────────────────────────────────────

def load_qwen3vl_emb_model(args):
    logger.info('开始加载 Qwen3-VL-Embedding 模型')

    processor = Qwen3VLProcessor.from_pretrained(
        args.pretrain_model_path,
        padding_side='right',
    )

    try:
        model = Qwen3VLForEmbedding.from_pretrained(
            args.pretrain_model_path,
            torch_dtype=torch.bfloat16,
        )
        logger.info(f"  - 隐藏层维度: {model.config.text_config.hidden_size}")
        logger.info(f"  - 数据类型: {next(model.parameters()).dtype}")
    except Exception as e:
        logger.error(f'模型加载失败：{e}')
        raise

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )

    try:
        model = get_peft_model(model, peft_config)

        if hasattr(args, 'use_gradient_checkpointing') and args.use_gradient_checkpointing:
            model.config.use_cache = False
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                logger.info("✓ 梯度检查点已启用")

        model.enable_input_require_grads()

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        logger.info(f"  - 可训练参数: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        logger.info(f"  - 总参数: {all_params:,} ({all_params/1e9:.2f}B)")
        logger.info(f"  - 可训练比例: {trainable_params/all_params*100:.4f}%")
    except Exception as e:
        logger.error(f"✗ LoRA 应用失败: {e}")
        raise

    return model, processor
