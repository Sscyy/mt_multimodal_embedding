import torch
import torch.nn as nn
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
    """
    分布式 MRL 对比学习训练器，支持梯度缓存（GradCache）。

    GradCache 工作原理（扩大有效 batch size 版本）：
      - 普通模式：每个 mini-batch 独立计算对比损失并更新参数
      - GradCache 模式：累积 gc_num_steps 个 mini-batch 的 embedding，
        拼成一个大 batch 再计算对比损失，实现等效 batch_size = train_batch_size * gc_num_steps
        而峰值显存只需一个 mini-batch 的激活值。
    """

    def __init__(
        self,
        model,
        train_dataloader,
        eval_dataloader,
        optimizer,
        scheduler,
        config,
        evaluator=None,
        local_rank=None,
        resume_from_checkpoint=None
    ):

        self.local_rank = local_rank if local_rank is not None else int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = dist.get_world_size()
        self.global_rank = dist.get_rank()
        self.device = torch.device(f"cuda:{self.local_rank}")
        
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

        # 梯度缓存（GradCache）配置
        # gc_num_steps: 累积多少个 mini-batch 再做一次对比 loss 计算和参数更新
        #   - None 或 1：不使用 GradCache，每个 mini-batch 独立训练
        #   - N > 1：累积 N 个 mini-batch 的 embedding，合成 N 倍大的有效 batch
        self.gc_num_steps = config.get('gc_num_steps', None)
        self.use_grad_cache = self.gc_num_steps is not None and self.gc_num_steps > 1
        if self.use_grad_cache:
            effective_bs = config.get('train_batch_size', 8) * self.gc_num_steps * self.world_size
            logger.info(f"启用梯度缓存 (GradCache)，累积步数={self.gc_num_steps}")
            logger.info(f"  有效 batch size: {effective_bs} "
                        f"(= {config.get('train_batch_size', 8)} × {self.gc_num_steps} steps × {self.world_size} GPUs)")

        # global_step 代表「优化器更新次数」（即完成一次完整对比 loss 计算的次数）
        # 普通模式下：每个 mini-batch 对应一个 global_step
        # GradCache 模式下：每 gc_num_steps 个 mini-batch 对应一个 global_step
        # eval_step_interval 和 save_interval 都以 global_step 为单位
        num_optimizer_steps_per_epoch = (
            len(train_dataloader) // self.gc_num_steps
            if self.use_grad_cache
            else len(train_dataloader)
        )
        self.eval_step_interval = max(1, int(num_optimizer_steps_per_epoch * self.eval_interval))

        # 全局已处理的 mini-batch 数（用于断点续传）
        self.total_batches_processed = 0

        # 混合精度
        self.mixed_precision = config.get('mixed_precision', True)
        self.autocast_dtype = torch.bfloat16 if config.get('bf16', True) else torch.float16

        # 目录
        self.output_dir = config['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)

        self.global_step = 0
        self.start_epoch = 0

        if resume_from_checkpoint:
            self._load_checkpoint(resume_from_checkpoint)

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

    def _load_checkpoint(self, checkpoint_path):
        """从检查点加载训练状态和模型权重"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点路径不存在: {checkpoint_path}")

        logger.info(f"正在加载检查点: {checkpoint_path}")

        try:
            # 加载训练状态
            state_file = os.path.join(checkpoint_path, 'training_state.pt')
            if os.path.exists(state_file):
                state = torch.load(state_file, map_location='cpu')

                # 处理GPU数量变化（类似原作者逻辑）
                saved_world_size = state.get('world_size', 1)
                if saved_world_size != self.world_size:
                    # 调整step：根据world_size比例缩放
                    old_step = state['global_step']
                    state['global_step'] = old_step * saved_world_size // self.world_size
                    logger.info(f"GPU数量变化({saved_world_size}→{self.world_size})，global_step已从{old_step}转换为{state['global_step']}")

                self.start_epoch = state['epoch']
                self.global_step = state['global_step']
                self.total_batches_processed = state.get('total_batches_processed', 0)

                # 加载优化器状态
                self.optimizer.load_state_dict(state['optimizer_state_dict'])

                # 加载调度器状态
                if self.scheduler is not None and state.get('scheduler_state_dict'):
                    self.scheduler.load_state_dict(state['scheduler_state_dict'])

                logger.info(f"✓ 训练状态已加载")
                logger.info(f"  恢复 Epoch: {self.start_epoch + 1}")
                logger.info(f"  恢复 Global Step: {self.global_step}")
                logger.info(f"  恢复 Total Batches Processed: {self.total_batches_processed}")
            else:
                logger.warning(f"⚠️  未找到 training_state.pt，仅加载模型权重")

            # 加载模型权重
            model_to_load = self.get_unwrapped_model(self.model)
            logger.info(f"正在从 {checkpoint_path} 加载模型权重...")
            model_to_load.load_adapter(checkpoint_path, adapter_name="default", is_trainable=True)

            logger.info(f"✓ 模型权重已加载")

        except Exception as e:
            logger.error(f"✗ 加载检查点失败: {e}")
            raise

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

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
        """
        GradCache 阶段三：重新前向（保留计算图），用缓存的梯度种子反向传播到模型参数。

        Args:
            inputs: 一个 mini-batch 的 inputs dict
            cached_grad: 对应这个 mini-batch 的 embedding 梯度，shape [B, D]
        """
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

    # ------------------------------------------------------------------
    # 损失计算（支持普通模式和 GradCache 模式）
    # ------------------------------------------------------------------

    def mrl_contrastive_loss(self, image_embeddings, text_embeddings):
        batch_size = image_embeddings.shape[0]

        # All-gather embeddings from all GPUs (带梯度)
        if self.world_size > 1:
            # 调试：打印 shape 信息，帮助排查卡死问题
            if self.global_step < 5 or self.global_step % 500 == 0:
                print(f"[Rank {self.global_rank}] Step {self.global_step} all_gather前: "
                           f"image_emb shape={image_embeddings.shape}, "
                           f"batch_size={batch_size}")

            # 收集所有 GPU 的 embeddings: [batch_size * world_size, D]
            global_image_embeddings = all_gather_with_grad(image_embeddings)
            global_text_embeddings = all_gather_with_grad(text_embeddings)

            labels = torch.arange(batch_size, device=self.device) + self.global_rank * batch_size
        else:
            # 单卡情况,不需要 all-gather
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

    # ------------------------------------------------------------------
    # 训练步骤
    # ------------------------------------------------------------------

    def train_step(self, batch):
        """普通训练步骤（无梯度缓存）：每个 mini-batch 独立计算对比损失"""
        try:
            image_inputs = batch['image_inputs']
            text_inputs = batch['text_inputs']

            # 提取 embedding
            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                    image_embeddings = self.extract_embedding(image_inputs)
                    text_embeddings = self.extract_embedding(text_inputs)
            else:
                image_embeddings = self.extract_embedding(image_inputs)
                text_embeddings = self.extract_embedding(text_inputs)

            # 确保所有 rank 都成功提取 embedding 后再进行 all_gather
            if self.world_size > 1:
                dist.barrier()

            # 计算损失（内部包含 all_gather）
            loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)

            # 反向传播
            loss.backward()

            # 梯度裁剪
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

            for batch in batches:
                img_inputs = {k: v.to(self.device) for k, v in batch['image_inputs'].items()
                              if isinstance(v, torch.Tensor)}
                txt_inputs = {k: v.to(self.device) for k, v in batch['text_inputs'].items()
                              if isinstance(v, torch.Tensor)}

                image_inputs_list.append(img_inputs)
                text_inputs_list.append(txt_inputs)

                image_emb_list.append(self._forward_no_grad(img_inputs))
                text_emb_list.append(self._forward_no_grad(txt_inputs))

            # 拼接成大 batch embedding：[B * gc_num_steps, D]
            image_embeddings = torch.cat(image_emb_list, dim=0)
            text_embeddings  = torch.cat(text_emb_list,  dim=0)

            # 确保所有 rank 完成阶段一
            if self.world_size > 1:
                dist.barrier()

            # ── 阶段二：用大 batch 计算对比损失，backward 到 embedding ─────
            # 此时 image_embeddings/text_embeddings 是叶子节点
            # backward 后 .grad 即为每个样本 embedding 的梯度种子
            loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
            loss.backward()

            # 按 mini-batch 大小切出每个 mini-batch 对应的梯度种子
            # image_embeddings.grad: [B * gc_num_steps, D] → 每段长度 B
            mini_batch_size = image_emb_list[0].shape[0]
            image_grad_list = image_embeddings.grad.split(mini_batch_size, dim=0)
            text_grad_list  = text_embeddings.grad.split(mini_batch_size,  dim=0)

            # ── 阶段三：逐 mini-batch 重新前向 + backward 到模型参数 ───────
            for img_inputs, img_grad in zip(image_inputs_list, image_grad_list):
                self._forward_with_grad(img_inputs, img_grad)

            for txt_inputs, txt_grad in zip(text_inputs_list, text_grad_list):
                self._forward_with_grad(txt_inputs, txt_grad)

            # ── 梯度裁剪 + 参数更新 ─────────────────────────────────────────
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

        epoch_start_time = time.time()
        # 记录本 epoch 实际执行了多少次优化器更新
        optimizer_steps_this_epoch = 0

        # 只在主进程显示进度条
        if self.is_main_process():
            pbar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")
        else:
            pbar = self.train_dataloader

        if self.use_grad_cache:
            # ── GradCache 模式：以 gc_num_steps 个 mini-batch 为一组处理 ──
            gc_n = self.gc_num_steps
            pending_batches = []   # 待累积的 mini-batch 缓冲区

            for batch_idx, batch in enumerate(pbar):

                # 断点续传：跳过已处理的 mini-batch
                batches_processed_in_current_epoch = (
                    self.total_batches_processed - epoch * len(self.train_dataloader)
                )
                if epoch == self.start_epoch and batch_idx < batches_processed_in_current_epoch:
                    continue

                pending_batches.append(batch)
                self.total_batches_processed += 1

                # 未凑满一组，继续收集
                if len(pending_batches) < gc_n:
                    continue

                # ── 凑满 gc_num_steps 个 mini-batch，执行一次完整训练 ──────
                step_start_time = time.time()
                loss_dict = self.train_step_grad_cache(pending_batches)
                step_time = time.time() - step_start_time

                pending_batches = []   # 清空缓冲区
                self.global_step += 1
                optimizer_steps_this_epoch += 1

                # 累加指标
                for key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]

                # 更新进度条
                if self.is_main_process() and isinstance(pbar, tqdm):
                    pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})

                # 记录日志
                if self.global_step % self.log_interval == 0:
                    logger.info(f"Step {self.global_step}:")
                    logger.info(f"  总损失: {loss_dict['total_loss']:.4f}")
                    for dim in self.nesting_dims:
                        logger.info(f"  {dim}维损失: {loss_dict[f'loss_{dim}']:.4f}")
                    logger.info(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
                    logger.info(f"  Step 耗时: {step_time:.2f}s")

                # 定期评估
                if self.eval_step_interval and self.global_step % self.eval_step_interval == 0:
                    self._run_eval()

                # 定期保存
                if self.global_step % self.save_interval == 0:
                    self._save_checkpoint_with_sync(epoch, batch_idx)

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
            # ── 普通模式：每个 mini-batch 独立训练 ─────────────────────────
            for batch_idx, batch in enumerate(pbar):

                batches_processed_in_current_epoch = (
                    self.total_batches_processed - epoch * len(self.train_dataloader)
                )
                if epoch == self.start_epoch and batch_idx < batches_processed_in_current_epoch:
                    continue

                step_start_time = time.time()
                loss_dict = self.train_step(batch)
                step_time = time.time() - step_start_time

                for key in loss_dict:
                    epoch_metrics[key] += loss_dict[key]

                self.total_batches_processed += 1
                self.global_step += 1
                optimizer_steps_this_epoch += 1

                # 更新进度条
                if self.is_main_process() and isinstance(pbar, tqdm):
                    pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})

                # 记录日志
                if self.global_step % self.log_interval == 0:
                    logger.info(f"Step {self.global_step}:")
                    logger.info(f"  总损失: {loss_dict['total_loss']:.4f}")
                    for dim in self.nesting_dims:
                        logger.info(f"  {dim}维损失: {loss_dict[f'loss_{dim}']:.4f}")
                    logger.info(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
                    logger.info(f"  Step 耗时: {step_time:.2f}s")

                # 定期评估
                if self.eval_step_interval and self.global_step % self.eval_step_interval == 0:
                    self._run_eval()

                # 定期保存
                if self.global_step % self.save_interval == 0:
                    self._save_checkpoint_with_sync(epoch, batch_idx)

        # 计算平均指标
        epoch_time = time.time() - epoch_start_time

        # 同步所有进程的指标
        if self.world_size > 1:
            for key in epoch_metrics:
                tensor = torch.tensor(epoch_metrics[key]).to(self.device)
                dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
                epoch_metrics[key] = tensor.item()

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

    # ------------------------------------------------------------------
    # 评估与保存（提取为独立方法，供两种训练模式复用）
    # ------------------------------------------------------------------

    def _run_eval(self):
        """在所有 rank 上执行评估，rank 0 汇总结果"""
        if self.evaluator is None:
            return

        try:
            if self.is_main_process():
                logger.info("")
                logger.info(f"触发评估 (Step {self.global_step})")

            self.model.eval()
            torch.cuda.empty_cache()
            import gc
            gc.collect()

            with torch.no_grad():
                local_stats = self.evaluator.evaluate_with_stats(
                    self.get_unwrapped_model(self.model),
                    self.eval_dataloader,
                    self.device
                )

            torch.cuda.empty_cache()
            gc.collect()

            if self.world_size > 1:
                all_stats = [None] * self.world_size
                dist.all_gather_object(all_stats, local_stats)

                if self.is_main_process():
                    avg_metrics = self.evaluator.aggregate_stats(all_stats)
                    self.evaluator.log_metrics(avg_metrics, step=self.global_step)
                    logger.info(f"✓ 评估完成 (Step {self.global_step})")
                    logger.info(f"  已聚合 {self.world_size} 个 rank 的评估结果")
            else:
                eval_metrics = self.evaluator.evaluate(
                    self.get_unwrapped_model(self.model),
                    self.eval_dataloader,
                    self.device
                )
                self.evaluator.log_metrics(eval_metrics, step=self.global_step)
                if self.is_main_process():
                    logger.info(f"✓ 评估完成 (Step {self.global_step})")

        except Exception as e:
            logger.error(f"✗ 评估失败 (Step {self.global_step}): {e}")
            logger.error("继续训练...")

        finally:
            self.model.train()

        if self.world_size > 1:
            try:
                dist.barrier()
            except Exception as e:
                logger.error(f"✗ [Rank {self.global_rank}] 评估后同步失败: {e}")
                raise

    def _save_checkpoint_with_sync(self, epoch, batch_idx):
        """保存检查点（主进程执行），所有进程同步等待"""
        if self.is_main_process():
            logger.info(f"保存模型检查点 (Step {self.global_step})...")
            try:
                self.save_checkpoint(epoch, batch_idx)
            except Exception as e:
                logger.error(f"✗ 模型保存失败: {e}")

        if self.world_size > 1:
            try:
                dist.barrier()
            except Exception as e:
                logger.error(f"✗ [Rank {self.global_rank}] 保存模型后同步失败: {e}")
                raise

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

        for epoch in range(self.start_epoch, num_epochs):
            self.train_epoch(epoch)

            # 每个 epoch 结束保存
            if self.is_main_process():
                logger.info(f"保存 Epoch {epoch+1} 检查点...")
                try:
                    self.save_checkpoint(epoch, -1)
                except Exception as e:
                    logger.error(f"✗ Epoch 检查点保存失败: {e}")

            # 同步所有进程
            if self.world_size > 1:
                try:
                    dist.barrier()
                except Exception as e:
                    logger.error(f"✗ [Rank {self.global_rank}] Epoch 结束同步失败: {e}")
                    raise

        if self.is_main_process():
            logger.info("训练完成!")
            logger.info(f"最终模型保存在: {self.output_dir}")

    def get_unwrapped_model(self, model):
        return model.module if hasattr(model, 'module') else model

    def save_checkpoint(self, epoch, batch_idx):
        checkpoint_dir = os.path.join(
            self.output_dir,
            f'checkpoint_0.1b_train_v1_epoch{epoch+1}_step{self.global_step}'
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        try:
            # 获取原始模型
            model_to_save = self.get_unwrapped_model(self.model)

            # 保存模型
            model_to_save.save_pretrained(checkpoint_dir)

            # 保存训练状态
            state_dict = {
                'epoch': epoch,
                'global_step': self.global_step,
                'total_batches_processed': self.total_batches_processed,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'config': self.config,
                'world_size': self.world_size  # 保存world_size用于跨GPU恢复
            }
            torch.save(state_dict, os.path.join(checkpoint_dir, 'training_state.pt'))

            # 清理显存和内存
            del state_dict
            torch.cuda.empty_cache()

            logger.info(f"✓ 模型检查点已保存: {checkpoint_dir}")

        except Exception as e:
            logger.error(f"✗ 模型检查点保存失败: {e}")

    def cleanup(self):
        """清理分布式环境"""
        if dist.is_initialized():
            dist.destroy_process_group()
