import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
import os
import logging
import time

try:
    import torch.distributed.nn.functional as dist_nn
    _HAS_DIST_NN = True
except Exception:
    dist_nn = None
    _HAS_DIST_NN = False

logger = logging.getLogger('training')

# NCCL 超时配置（秒）
NCCL_TIMEOUT_DEFAULT = 1800


class AllGather(torch.autograd.Function):
    """
    All-gather with gradient back-propagation.
    从所有 GPU 收集 tensor,并保持梯度流动。
    """
    @staticmethod
    def forward(ctx, tensor):

        if not dist.is_initialized() or dist.get_world_size() == 1:
            return tensor

        ctx.rank = dist.get_rank()
        ctx.world_size = dist.get_world_size()

        # 收集所有 GPU 的 tensor
        gathered_tensors = [torch.zeros_like(tensor) for _ in range(ctx.world_size)]
        dist.all_gather(gathered_tensors, tensor)

        # 拼接成 [B * world_size, D]
        gathered = torch.cat(gathered_tensors, dim=0)

        return gathered

    @staticmethod
    def backward(ctx, grad_output):
        """
        Args:
            grad_output: [B * world_size, D] 全局梯度
        Returns:
            grad_input: [B, D] 当前 GPU 的梯度
        """
        if not dist.is_initialized() or ctx.world_size == 1:
            return grad_output

        # 聚合所有 rank 的梯度，使全局负样本参与反向传播
        grad_output = grad_output.contiguous()
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM)

        # 将全局梯度按 world_size 分割
        grad_list = grad_output.chunk(ctx.world_size, dim=0)

        # 只返回属于当前 rank 的梯度
        grad_input = grad_list[ctx.rank].contiguous()

        return grad_input


def all_gather_with_grad(tensor):
    """
    对 tensor 执行 all_gather,并保持梯度回传。

    Args:
        tensor: [B, D] 本地 tensor
    Returns:
        gathered: [B * world_size, D] 全局 tensor
    """
    if _HAS_DIST_NN:
        gathered = dist_nn.all_gather(tensor)
        return torch.cat(gathered, dim=0)

    return AllGather.apply(tensor)


class DistributedMRLTrainer:

    def __init__(
        self,
        model,
        train_dataloader,
        optimizer,
        scheduler,
        config,
        local_rank=None,
    ):

        self.local_rank = local_rank if local_rank is not None else int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = dist.get_world_size()
        self.global_rank = dist.get_rank()
        self.device = torch.device(f"cuda:{self.local_rank}")

        self.model = model
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler

        # 保存配置
        self.config = config

        # 训练参数
        self.nesting_dims = config['nesting_dims']
        self.temperature = config.get('temperature', 0.07)
        self.ntp_loss_weight = config.get('ntp_loss_weight', 0.0)
        self.use_ntp = self.ntp_loss_weight > 0.0
        if self.use_ntp:
            logger.info(f"启用 NTP Loss，权重={self.ntp_loss_weight}")
        self.log_interval = config.get('log_interval', 10)

        self.gc_num_steps = config.get('gc_num_steps', None)
        self.use_grad_cache = self.gc_num_steps is not None and self.gc_num_steps > 1
        if self.use_grad_cache:
            effective_bs = config.get('train_batch_size', 8) * self.gc_num_steps * self.world_size
            logger.info(f"启用梯度缓存 (GradCache)，累积步数={self.gc_num_steps}")
            logger.info(f"  有效 batch size: {effective_bs} "
                        f"(= {config.get('train_batch_size', 8)} × {self.gc_num_steps} steps × {self.world_size} GPUs)")

        # 混合精度
        self.mixed_precision = config.get('mixed_precision', True)
        self.autocast_dtype = torch.bfloat16 if config.get('bf16', True) else torch.float16

        # 目录
        self.output_dir = config['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)

        self.global_step = 0

        # 应用 DDP 包装
        if self.world_size > 1:
            logger.info(f"应用 DDP 包装 (rank={self.global_rank})")
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )
            logger.info('ddp done !!!')

    def is_main_process(self):
        """判断是否为主进程"""
        return self.global_rank == 0

    def _forward_no_grad(self, inputs):
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.no_grad():
            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                    outputs = self.model(
                        **inputs,
                        output_hidden_states=True,
                        return_dict=True
                    )
            else:
                outputs = self.model(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True
                )
            last_hidden_state = outputs.hidden_states[-1]
            attention_mask = inputs['attention_mask']
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask  # [B, D]

        # detach 后设置 requires_grad，使其作为"叶子节点"接收来自损失的梯度
        pooled = pooled.detach().requires_grad_(True)
        return pooled

    def _forward_with_grad(self, inputs, cached_grad):

        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        if self.mixed_precision:
            with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                outputs = self.model(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True
                )
        else:
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        last_hidden_state = outputs.hidden_states[-1]
        attention_mask = inputs['attention_mask']
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = sum_embeddings / sum_mask  # [B, D]

        # 以缓存的梯度作为种子，将梯度链路延伸到模型参数
        pooled.backward(cached_grad)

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
            logger.error(f"✗ [Rank {self.global_rank}] GPU 显存不足 (extract_embedding): {e}")
            logger.error(f"  当前显存: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")
            logger.error(f"  已预留: {torch.cuda.memory_reserved()/1024**3:.2f} GiB")
            raise
        except Exception as e:
            logger.error(f"✗ extract_embedding 失败: {e}")
            raise

    def mrl_contrastive_loss(self, image_embeddings, text_embeddings):
        batch_size = image_embeddings.shape[0]

        # All-gather embeddings from all GPUs (带梯度)
        if self.world_size > 1:
            if self.global_step < 5 or self.global_step % 500 == 0:
                print(f"[Rank {self.global_rank}] Step {self.global_step} all_gather前: "
                           f"image_emb shape={image_embeddings.shape}, "
                           f"batch_size={batch_size}")

            # 收集所有 GPU 的 embeddings: [batch_size * world_size, D]
            global_image_embeddings = all_gather_with_grad(image_embeddings)
            global_text_embeddings = all_gather_with_grad(text_embeddings)

            labels = torch.arange(batch_size, device=self.device) + self.global_rank * batch_size
        else:
            global_image_embeddings = image_embeddings
            global_text_embeddings = text_embeddings
            labels = torch.arange(batch_size, device=self.device)

        total_loss = 0
        loss_dict = {}

        # 对每个嵌套维度计算损失
        for dim in self.nesting_dims:
            img_emb_d = image_embeddings[:, :dim]  # [batch_size, dim]
            txt_emb_d = text_embeddings[:, :dim]   # [batch_size, dim]

            global_img_emb_d = global_image_embeddings[:, :dim]  # [batch_size*world_size, dim]
            global_txt_emb_d = global_text_embeddings[:, :dim]   # [batch_size*world_size, dim]

            # 归一化
            img_emb_d = F.normalize(img_emb_d, p=2, dim=1)
            txt_emb_d = F.normalize(txt_emb_d, p=2, dim=1)
            global_img_emb_d = F.normalize(global_img_emb_d, p=2, dim=1)
            global_txt_emb_d = F.normalize(global_txt_emb_d, p=2, dim=1)

            # 相似度矩阵 (local query × global key)
            similarity_i2t = torch.matmul(img_emb_d, global_txt_emb_d.T) / self.temperature
            similarity_t2i = torch.matmul(txt_emb_d, global_img_emb_d.T) / self.temperature

            # 对比学习损失
            loss_i2t = F.cross_entropy(similarity_i2t, labels)
            loss_t2i = F.cross_entropy(similarity_t2i, labels)
            loss_d = (loss_i2t + loss_t2i) / 2.0

            # 累加
            total_loss += loss_d
            loss_dict[f'loss_{dim}'] = loss_d.item()

        # 平均
        total_loss = total_loss / len(self.nesting_dims)
        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict

    def compute_ntp_loss(self, ntp_inputs):
        inputs = {k: v.to(self.device) for k, v in ntp_inputs.items() if isinstance(v, torch.Tensor)}
        # Remove 'labels' — we compute loss manually via causal shift
        labels = inputs.pop('labels')

        if self.mixed_precision:
            with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                outputs = self.model(**inputs, return_dict=True)
        else:
            outputs = self.model(**inputs, return_dict=True)

        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return loss

    def train_step(self, batch):
        try:
            image_inputs = batch['image_inputs']
            text_inputs = batch['text_inputs']

            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                    image_embeddings = self.extract_embedding(image_inputs)
                    text_embeddings = self.extract_embedding(text_inputs)
                    if self.world_size > 1:
                        dist.barrier()
                    loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
            else:
                image_embeddings = self.extract_embedding(image_inputs)
                text_embeddings = self.extract_embedding(text_inputs)
                if self.world_size > 1:
                    dist.barrier()
                loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)

            if self.use_ntp:
                ntp_loss = self.compute_ntp_loss(batch['ntp_inputs'])
                loss = loss + self.ntp_loss_weight * ntp_loss
                loss_dict['ntp_loss'] = ntp_loss.item()
                loss_dict['total_loss'] = loss.item()

            loss.backward()

            if self.config.get('max_grad_norm', None):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )

            self.optimizer.step()
            self.optimizer.zero_grad()

            if self.scheduler is not None:
                self.scheduler.step()

            return loss_dict

        except Exception as e:
            logger.error(f"✗ 训练步骤失败 (Step {self.global_step}): {e}")
            raise

    def train_step_grad_cache(self, batches):

        try:
            image_emb_list = []
            text_emb_list  = []
            # 同时保存原始 inputs，供阶段三重新前向使用
            image_inputs_list = []
            text_inputs_list  = []

            ntp_loss_accum = 0.0

            for batch in batches:
                img_inputs = {k: v.to(self.device) for k, v in batch['image_inputs'].items()
                              if isinstance(v, torch.Tensor)}
                txt_inputs = {k: v.to(self.device) for k, v in batch['text_inputs'].items()
                              if isinstance(v, torch.Tensor)}

                image_inputs_list.append(img_inputs)
                text_inputs_list.append(txt_inputs)

                image_emb_list.append(self._forward_no_grad(img_inputs))
                text_emb_list.append(self._forward_no_grad(txt_inputs))

                if self.use_ntp:
                    ntp_loss = self.compute_ntp_loss(batch['ntp_inputs'])
                    scaled_ntp_loss = self.ntp_loss_weight * ntp_loss / len(batches)
                    scaled_ntp_loss.backward()
                    ntp_loss_accum += ntp_loss.item()

            # 拼接成大 batch embedding：[B * gc_num_steps, D]
            image_embeddings = torch.cat(image_emb_list, dim=0)
            text_embeddings  = torch.cat(text_emb_list,  dim=0)

            # torch.cat 产生的是非叶子节点，backward 后 .grad 默认为 None
            # 必须显式 retain_grad() 才能在 backward 后读取梯度
            image_embeddings.retain_grad()
            text_embeddings.retain_grad()

            if self.world_size > 1:
                dist.barrier()

            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                    loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
            else:
                loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
            loss.backward()

            mini_batch_size = image_emb_list[0].shape[0]
            image_grad_list = image_embeddings.grad.split(mini_batch_size, dim=0)
            text_grad_list  = text_embeddings.grad.split(mini_batch_size,  dim=0)

            for img_inputs, img_grad in zip(image_inputs_list, image_grad_list):
                self._forward_with_grad(img_inputs, img_grad)

            for txt_inputs, txt_grad in zip(text_inputs_list, text_grad_list):
                self._forward_with_grad(txt_inputs, txt_grad)

            if self.config.get('max_grad_norm', None):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )

            self.optimizer.step()
            self.optimizer.zero_grad()

            if self.scheduler is not None:
                self.scheduler.step()

            if self.use_ntp:
                loss_dict['ntp_loss'] = ntp_loss_accum / len(batches)
                loss_dict['total_loss'] = loss_dict['total_loss'] + self.ntp_loss_weight * loss_dict['ntp_loss']

            return loss_dict

        except Exception as e:
            logger.error(f"✗ GradCache 训练步骤失败 (Step {self.global_step}): {e}")
            raise

    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model.train()

        # 设置采样器的 epoch (确保每个 epoch 数据顺序不同)
        if hasattr(self.train_dataloader.sampler, 'set_epoch'):
            self.train_dataloader.sampler.set_epoch(epoch)

        if self.world_size > 1:
            dist.barrier()

        epoch_metrics = {f'loss_{dim}': 0 for dim in self.nesting_dims}
        epoch_metrics['total_loss'] = 0
        if self.use_ntp:
            epoch_metrics['ntp_loss'] = 0

        epoch_start_time = time.time()
        optimizer_steps_this_epoch = 0

        # 只在主进程显示进度条
        if self.is_main_process():
            pbar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")
        else:
            pbar = self.train_dataloader

        if self.use_grad_cache:
            gc_n = self.gc_num_steps
            pending_batches = []

            for batch in pbar:
                pending_batches.append(batch)

                # 未凑满一组，继续收集
                if len(pending_batches) < gc_n:
                    continue

                step_start_time = time.time()
                loss_dict = self.train_step_grad_cache(pending_batches)
                step_time = time.time() - step_start_time

                pending_batches = []
                self.global_step += 1
                optimizer_steps_this_epoch += 1

                for key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]

                if self.is_main_process() and isinstance(pbar, tqdm):
                    pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})

                if self.global_step % self.log_interval == 0:
                    logger.info(f"Step {self.global_step}:")
                    logger.info(f"  总损失: {loss_dict['total_loss']:.4f}")
                    if self.use_ntp and 'ntp_loss' in loss_dict:
                        logger.info(f"  NTP损失: {loss_dict['ntp_loss']:.4f}")
                    for dim in self.nesting_dims:
                        logger.info(f"  {dim}维损失: {loss_dict[f'loss_{dim}']:.4f}")
                    logger.info(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
                    logger.info(f"  Step 耗时: {step_time:.2f}s")

            # 处理 epoch 末尾不足 gc_num_steps 的剩余 mini-batch
            if len(pending_batches) > 0:
                if self.is_main_process():
                    logger.info(f"处理 epoch 末尾剩余 {len(pending_batches)} 个 mini-batch...")
                step_start_time = time.time()
                loss_dict = self.train_step_grad_cache(pending_batches)
                step_time = time.time() - step_start_time

                self.global_step += 1
                optimizer_steps_this_epoch += 1

                for key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]

                if self.is_main_process():
                    logger.info(f"Step {self.global_step} (末尾残余批次):")
                    logger.info(f"  总损失: {loss_dict['total_loss']:.4f}")
                    logger.info(f"  Step 耗时: {step_time:.2f}s")

        else:
            for batch in pbar:
                step_start_time = time.time()
                loss_dict = self.train_step(batch)
                step_time = time.time() - step_start_time

                for key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]

                self.global_step += 1
                optimizer_steps_this_epoch += 1

                if self.is_main_process() and isinstance(pbar, tqdm):
                    pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})

                if self.global_step % self.log_interval == 0:
                    logger.info(f"Step {self.global_step}:")
                    logger.info(f"  总损失: {loss_dict['total_loss']:.4f}")
                    if self.use_ntp and 'ntp_loss' in loss_dict:
                        logger.info(f"  NTP损失: {loss_dict['ntp_loss']:.4f}")
                    for dim in self.nesting_dims:
                        logger.info(f"  {dim}维损失: {loss_dict[f'loss_{dim}']:.4f}")
                    logger.info(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
                    logger.info(f"  Step 耗时: {step_time:.2f}s")

        epoch_time = time.time() - epoch_start_time

        avg_loss = (
            epoch_metrics['total_loss'] / optimizer_steps_this_epoch
            if optimizer_steps_this_epoch > 0
            else 0.0
        )
        logger.info(f"Epoch {epoch+1} 完成:")
        logger.info(f"  总耗时: {epoch_time/60:.2f}min")
        logger.info(f"  优化器更新次数: {optimizer_steps_this_epoch}")
        logger.info(f"  平均 Step 耗时: {epoch_time/max(optimizer_steps_this_epoch,1):.2f}s")
        logger.info(f"  吞吐量: {len(self.train_dataloader.dataset)/epoch_time:.2f} samples/s")
        logger.info(f"  平均总损失: {avg_loss:.4f}")


    def train(self, num_epochs):
        logger.info("="*80)
        logger.info("开始分布式训练")
        logger.info(f"  总 Epoch 数: {num_epochs}")
        logger.info(f"  每 Epoch Mini-batch 数: {len(self.train_dataloader)}")
        logger.info(f"  每设备 Mini-batch Size: {self.config.get('train_batch_size', 8)}")
        logger.info(f"  总样本数: {len(self.train_dataloader.dataset):,}")
        logger.info(f"  World Size: {self.world_size}")
        if self.use_grad_cache:
            logger.info(f"  GradCache 累积步数: {self.gc_num_steps}")
            logger.info(f"  有效 Batch Size: "
                        f"{self.config.get('train_batch_size', 8) * self.gc_num_steps * self.world_size}")
        else:
            logger.info(f"  有效 Batch Size: {self.config.get('train_batch_size', 8) * self.world_size}")
        logger.info("="*80)

        if self.world_size > 1:
            dist.barrier()

        for epoch in range(num_epochs):
            self.train_epoch(epoch)

            # epoch 结束保存（只在主进程保存）
            if self.is_main_process():
                logger.info(f"保存 Epoch {epoch+1} 检查点...")
                self.save_checkpoint(epoch)

            # 同步所有进程
            if self.world_size > 1:
                try:
                    dist.barrier()
                except Exception as e:
                    logger.error(f"✗ [Rank {self.global_rank}] Epoch 结束同步失败: {e}")
                    raise

        if self.is_main_process():
            logger.info("训练完成!")
            logger.info(f"模型已保存至: {self.output_dir}")

    def get_unwrapped_model(self, model):
        return model.module if hasattr(model, 'module') else model

    def save_checkpoint(self, epoch):
        checkpoint_dir = os.path.join(
            self.output_dir,
            f'checkpoint_epoch{epoch+1}_step{self.global_step}'
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        model_to_save = self.get_unwrapped_model(self.model)
        model_to_save.save_pretrained(checkpoint_dir)

        state_dict = {
            'epoch': epoch,
            'global_step': self.global_step,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'config': self.config,
        }
        torch.save(state_dict, os.path.join(checkpoint_dir, 'training_state.pt'))
        del state_dict
        torch.cuda.empty_cache()

        logger.info(f"✓ 检查点已保存: {checkpoint_dir}")

    def cleanup(self):
        """清理分布式环境"""
        if dist.is_initialized():
            dist.destroy_process_group()
