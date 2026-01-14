import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import deepspeed
from tqdm import tqdm
import os
import json
from datetime import datetime
import logging
import time

logger = logging.getLogger('training')

class DeepSpeedMRLTrainer:
    """DeepSpeed 分布式 MRL 对比学习训练器"""

    def __init__(
        self,
        model,
        train_dataloader,
        eval_dataloader,
        config,
        ds_config,
        evaluator=None,
        local_rank=None
    ):

        self.local_rank = local_rank if local_rank is not None else int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.global_rank = int(os.environ.get("RANK", 0))

        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.local_rank)

        if self.is_main_process():
            logger.info(f"初始化 DeepSpeed 训练器")
            logger.info(f"  Local Rank: {self.local_rank}")
            logger.info(f"  Global Rank: {self.global_rank}")
            logger.info(f"  World Size: {self.world_size}")

        # DeepSpeed 初始化
        self.model_engine, self.optimizer, _, self.scheduler = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_config,
        )

        if self.is_main_process():
            logger.info("✓ DeepSpeed 引擎初始化完成")

        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.evaluator = evaluator

        # 保存配置
        self.config = config

        # 训练参数
        self.nesting_dims = config['nesting_dims']
        self.temperature = config.get('temperature', 0.07)
        self.log_interval = config.get('log_interval', 10)
        self.save_interval = config.get('save_interval', 500)
        self.eval_interval = config.get('eval_interval', 0.1)
        self.eval_step_interval = int(len(train_dataloader) * self.eval_interval) if self.eval_interval else None

        # 目录
        self.output_dir = config['output_dir']
        self.log_dir = config['log_dir']
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        self.log_file = os.path.join(
            self.log_dir,
            f'train_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}_rank{self.global_rank}.jsonl'
        )

        self.global_step = 0

        # 日志
        self.setup_logging()

    def is_main_process(self):
        """判断是否为主进程"""
        return self.global_rank == 0

    def setup_logging(self):
        """配置日志"""
        logger = logging.getLogger('training')
        if logger.handlers:
            return

        if self.is_main_process():
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
        else:
            logging.basicConfig(level=logging.WARNING)

    def extract_embedding(self, inputs):
        try:
            # 移到设备
            inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

            # 前向传播
            outputs = self.model_engine.module(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            last_hidden_state = outputs.hidden_states[-1]  # [B, L, D]

            attention_mask = inputs['attention_mask']
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)

            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask  # [B, D]
            return pooled

        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"✗ [Rank {self.global_rank}] GPU 显存不足 (extract_embedding): {e}")
            logger.error(f"  当前显存: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")
            logger.error(f"  已预留: {torch.cuda.memory_reserved()/1024**3:.2f} GiB")
            raise
        except Exception as e:
            if self.is_main_process():
                logger.error(f"✗ extract_embedding 失败: {e}")
            raise

    def mrl_contrastive_loss(self, image_embeddings, text_embeddings):
        """MRL 对比学习损失"""
        batch_size = image_embeddings.shape[0]
        labels = torch.arange(batch_size, device=self.device)

        total_loss = 0
        loss_dict = {}

        # 对每个嵌套维度计算损失
        for dim in self.nesting_dims:
            # 切片
            img_emb_d = image_embeddings[:, :dim]
            txt_emb_d = text_embeddings[:, :dim]

            # 归一化
            img_emb_d = F.normalize(img_emb_d, p=2, dim=1)
            txt_emb_d = F.normalize(txt_emb_d, p=2, dim=1)

            # 相似度矩阵
            similarity = torch.matmul(img_emb_d, txt_emb_d.T) / self.temperature

            # 对比学习损失
            loss_i2t = F.cross_entropy(similarity, labels)
            loss_t2i = F.cross_entropy(similarity.T, labels)
            loss_d = (loss_i2t + loss_t2i) / 2.0

            # 累加
            total_loss += loss_d
            loss_dict[f'loss_{dim}'] = loss_d.item()

        # 平均
        total_loss = total_loss / len(self.nesting_dims)
        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict

    def train_step(self, batch):
        """单步训练"""
        try:
            image_inputs = batch['image_inputs']
            text_inputs = batch['text_inputs']

            # 提取 embedding
            image_embeddings = self.extract_embedding(image_inputs)
            text_embeddings = self.extract_embedding(text_inputs)
            loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)

            # DeepSpeed 反向传播
            self.model_engine.backward(loss)
            self.model_engine.step()

            return loss_dict

        except Exception as e:
            if self.is_main_process():
                logger.error(f"✗ 训练步骤失败 (Step {self.global_step}): {e}")
            raise

    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model_engine.train()

        # 设置采样器的 epoch (确保每个 epoch 数据顺序不同)
        if hasattr(self.train_dataloader.sampler, 'set_epoch'):
            self.train_dataloader.sampler.set_epoch(epoch)

        epoch_metrics = {f'loss_{dim}': 0 for dim in self.nesting_dims}
        epoch_metrics['total_loss'] = 0

        epoch_start_time = time.time()

        # 只在主进程显示进度条
        if self.is_main_process():
            pbar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")
        else:
            pbar = self.train_dataloader

        for batch_idx, batch in enumerate(pbar):
            step_start_time = time.time()
            metrics = self.train_step(batch)
            step_time = time.time() - step_start_time

            # 累加指标
            for key in metrics:
                epoch_metrics[key] += metrics[key]

            self.global_step += 1

            # 更新进度条 (仅主进程)
            if self.is_main_process() and isinstance(pbar, tqdm):
                pbar.set_postfix({
                    'loss': f"{metrics['total_loss']:.4f}",
                })

            # 记录日志 (仅主进程)
            if self.is_main_process() and self.global_step % self.log_interval == 0:
                logger.info(f"Step {self.global_step}:")
                logger.info(f"  总损失: {metrics['total_loss']:.4f}")
                for dim in self.nesting_dims:
                    logger.info(f"  {dim}维损失: {metrics[f'loss_{dim}']:.4f}")
                logger.info(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
                logger.info(f"  Step 耗时: {step_time:.2f}s")

            # 定期评估 (仅主进程)
            if self.evaluator and self.eval_dataloader and self.eval_step_interval:
                if self.global_step % self.eval_step_interval == 0:
                    if self.is_main_process():
                        try:
                            logger.info("")
                            logger.info(f"触发评估 (Step {self.global_step})")

                            self.model_engine.eval()

                            with torch.no_grad():
                                eval_metrics = self.evaluator.evaluate(
                                    self.model_engine.module,
                                    self.eval_dataloader,
                                    self.device
                                )
                                self.evaluator.log_metrics(eval_metrics, step=self.global_step)

                            torch.cuda.empty_cache()

                        except Exception as e:
                            logger.error(f"✗ 评估失败 (Step {self.global_step}): {e}")
                            logger.error("继续训练...")

                        finally:
                            self.model_engine.train()

                    if self.world_size > 1:
                        dist.barrier()

            # 保存模型 (仅主进程)
            if self.global_step % self.save_interval == 0:
                if self.is_main_process():
                    logger.info(f"保存模型检查点 (Step {self.global_step})...")
                    self.save_checkpoint(epoch, batch_idx)

        # 计算平均指标
        epoch_time = time.time() - epoch_start_time
        num_batches = len(self.train_dataloader)

        if self.is_main_process():
            logger.info(f"Epoch {epoch+1} 完成:")
            logger.info(f"  总耗时: {epoch_time/60:.2f}min")
            logger.info(f"  平均 Step 耗时: {epoch_time/num_batches:.2f}s")
            logger.info(f"  吞吐量: {len(self.train_dataloader.dataset)/epoch_time:.2f} samples/s")
            logger.info(f"  平均总损失: {epoch_metrics['total_loss']/num_batches:.4f}")

    def train(self, num_epochs):
        if self.is_main_process():
            logger.info("="*80)
            logger.info("开始 DeepSpeed 分布式训练")
            logger.info(f"  总 Epoch 数: {num_epochs}")
            logger.info(f"  每 Epoch Batch 数: {len(self.train_dataloader)}")
            logger.info(f"  总训练步数: {num_epochs * len(self.train_dataloader)}")
            logger.info(f"  每设备 Batch Size: {self.config.get('train_batch_size', 8)}")
            logger.info(f"  总样本数: {len(self.train_dataloader.dataset):,}")
            logger.info(f"  World Size: {self.world_size}")
            logger.info(f"  有效 Batch Size: {self.config.get('train_batch_size', 8) * self.world_size}")
            logger.info("="*80)

        for epoch in range(num_epochs):
            self.train_epoch(epoch)

            # 每个 epoch 结束保存
            if self.is_main_process():
                logger.info(f"保存 Epoch {epoch+1} 检查点...")
                self.save_checkpoint(epoch, -1)

        if self.is_main_process():
            logger.info("训练完成!")
            logger.info(f"最终模型保存在: {self.output_dir}")

    def save_checkpoint(self, epoch, batch_idx):
        """保存检查点 (DeepSpeed 方式)"""
        if not self.is_main_process():
            return

        checkpoint_dir = os.path.join(
            self.output_dir,
            f'checkpoint_epoch{epoch+1}_step{self.global_step}'
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        try:
            # DeepSpeed 保存
            # 保存模型权重
            self.model_engine.save_checkpoint(
                save_dir=checkpoint_dir,
                tag=f"epoch{epoch+1}_step{self.global_step}"
            )

            # 额外保存 HuggingFace 格式 (方便推理)
            model_to_save = self.model_engine.module
            model_to_save.save_pretrained(os.path.join(checkpoint_dir, "hf_model"))

            # 保存训练配置
            torch.save({
                'epoch': epoch,
                'global_step': self.global_step,
                'config': self.config
            }, os.path.join(checkpoint_dir, 'training_state.pt'))

            logger.info(f"✓ 模型检查点已保存: {checkpoint_dir}")

        except Exception as e:
            logger.error(f"✗ 模型检查点保存失败: {e}")
