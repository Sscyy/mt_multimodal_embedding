import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from tqdm import tqdm
import os
import json
from datetime import datetime
import logging
import time

logger = logging.getLogger('training')

class DistributedMRLTrainer:
    """分布式 MRL 对比学习训练器"""

    def __init__(
        self,
        model,
        train_dataloader,
        eval_dataloader,
        optimizer,
        scheduler,
        config,
        evaluator=None,
        local_rank=None
    ):
        """
        初始化分布式训练器

        Args:
            model: Qwen3-VL 模型
            train_dataloader: 训练数据加载器
            eval_dataloader: 评估数据加载器
            optimizer: 优化器
            scheduler: 学习率调度器
            config: 训练配置字典
            evaluator: 评估器
            local_rank: 本地 rank (可选)
        """

        # 配置
        if dist.is_initialized():
            print('现在是创建训练器环节，已经初始化过了')
            self.local_rank = local_rank if local_rank is not None else int(os.environ.get("LOCAL_RANK", 0))
            self.world_size = dist.get_world_size()
            self.global_rank = dist.get_rank()
        else:
            print('现在是创建训练器环节，未初始化')
            self.local_rank = 0
            self.world_size = 1
            self.global_rank = 0

        # 设置设备
        torch.cuda.set_device(local_rank)

        # DDP
        devices = set(param.device for param in model.parameters())
        num_params = sum(p.numel() for p in model.parameters())
        size_params = len(list(model.parameters()))
        print(f"霍士杰 应用 DDP 包装 {self.world_size} {self.local_rank} {devices} {num_params} {size_params}")

        if self.world_size > 1:
            if self.is_main_process():
                logger.info(f"应用 DDP 包装")
            
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=config.get('find_unused_parameters', True),
                broadcast_buffers=False,
            )
            print('ddp done')
            if self.is_main_process():
                logger.info('model ddp done')

        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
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

        # 混合精度
        self.mixed_precision = config.get('mixed_precision', True)
        self.autocast_dtype = torch.bfloat16 if config.get('bf16', True) else torch.float16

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

    def setup_distributed(self, local_rank=None):
        """初始化分布式环境"""
        if local_rank is not None:
            os.environ["LOCAL_RANK"] = str(local_rank)

        if dist.is_initialized():
            return

        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            # torchrun 启动
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ["LOCAL_RANK"])

            # 初始化进程组
            dist.init_process_group(
                backend="nccl",  # GPU 使用 nccl
                init_method="env://",
                world_size=world_size,
                rank=rank
            )

            # 设置随机种子
            torch.manual_seed(42 + rank)

            if rank == 0:
                logger.info(f"[Rank {rank}] 分布式初始化完成: "
                          f"world_size={world_size}, local_rank={local_rank}")

    def get_local_rank(self):
        """获取 local rank"""
        if "LOCAL_RANK" in os.environ:
            return int(os.environ["LOCAL_RANK"])
        return 0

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
            outputs = self.model(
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
            # 记录错误信息（每个进程都记录自己的）
            logger.error(f"✗ [Rank {self.global_rank}] GPU 显存不足 (extract_embedding): {e}")
            logger.error(f"  当前显存: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")
            logger.error(f"  已预留: {torch.cuda.memory_reserved()/1024**3:.2f} GiB")
            # 直接抛出异常，让 DDP 自动处理进程退出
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
            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                    image_embeddings = self.extract_embedding(image_inputs)
                    text_embeddings = self.extract_embedding(text_inputs)
                    loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
            else:
                image_embeddings = self.extract_embedding(image_inputs)
                text_embeddings = self.extract_embedding(text_inputs)
                loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            if self.config.get('max_grad_norm', None):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )

            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            return loss_dict

        except Exception as e:
            if self.is_main_process():
                logger.error(f"✗ 训练步骤失败 (Step {self.global_step}): {e}")
            raise

    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model.train()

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

                            self.model.eval()

                            with torch.no_grad():
                                eval_metrics = self.evaluator.evaluate(
                                    self.get_unwrapped_model(self.model),
                                    self.eval_dataloader,
                                    self.device
                                )
                                self.evaluator.log_metrics(eval_metrics, step=self.global_step)

                            torch.cuda.empty_cache()

                        except Exception as e:
                            logger.error(f"✗ 评估失败 (Step {self.global_step}): {e}")
                            logger.error("继续训练...")
                            self.model.train()

                        finally:
                            self.model.train()

                    # 同步所有进程
                    if self.world_size > 1:
                        dist.barrier()

            # 保存模型 (仅主进程)
            if self.global_step % self.save_interval == 0:
                if self.is_main_process():
                    logger.info(f"保存模型检查点 (Step {self.global_step})...")
                    self.save_checkpoint(epoch, batch_idx)

                # 同步所有进程
                if self.world_size > 1:
                    dist.barrier()

        # 计算平均指标
        epoch_time = time.time() - epoch_start_time
        num_batches = len(self.train_dataloader)

        # 同步所有进程的指标
        if self.world_size > 1:
            for key in epoch_metrics:
                tensor = torch.tensor(epoch_metrics[key]).to(self.device)
                dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
                epoch_metrics[key] = tensor.item()

        if self.is_main_process():
            logger.info(f"Epoch {epoch+1} 完成:")
            logger.info(f"  总耗时: {epoch_time/60:.2f}min")
            logger.info(f"  平均 Step 耗时: {epoch_time/num_batches:.2f}s")
            logger.info(f"  吞吐量: {len(self.train_dataloader.dataset)/epoch_time:.2f} samples/s")
            logger.info(f"  平均总损失: {epoch_metrics['total_loss']/num_batches:.4f}")

    def train(self, num_epochs):
        if self.is_main_process():
            logger.info("="*80)
            logger.info("开始分布式训练")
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

            # 同步所有进程
            if self.world_size > 1:
                dist.barrier()

        if self.is_main_process():
            logger.info("训练完成!")
            logger.info(f"最终模型保存在: {self.output_dir}")

    def get_unwrapped_model(self, model):

        return model.module if hasattr(model, 'module') else model

    def save_checkpoint(self, epoch, batch_idx):
        if not self.is_main_process():
            return

        checkpoint_dir = os.path.join(
            self.output_dir,
            f'checkpoint_epoch{epoch+1}_step{self.global_step}'
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        try:
            # 获取原始模型
            model_to_save = self.get_unwrapped_model(self.model)

            # 保存模型
            model_to_save.save_pretrained(checkpoint_dir)

            # 保存训练状态
            torch.save({
                'epoch': epoch,
                'global_step': self.global_step,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'config': self.config
            }, os.path.join(checkpoint_dir, 'training_state.pt'))

            logger.info(f"✓ 模型检查点已保存: {checkpoint_dir}")

        except Exception as e:
            logger.error(f"✗ 模型检查点保存失败: {e}")

    def cleanup(self):
        """清理分布式环境"""
        if dist.is_initialized():
            dist.destroy_process_group()