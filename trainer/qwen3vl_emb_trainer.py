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


# ─────────────────────────────────────────────
# All-gather with gradient（与 distributed_mrl_trainer 一致）
# ─────────────────────────────────────────────

class AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return tensor
        ctx.rank = dist.get_rank()
        ctx.world_size = dist.get_world_size()
        gathered = [torch.zeros_like(tensor) for _ in range(ctx.world_size)]
        dist.all_gather(gathered, tensor)
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        if not dist.is_initialized() or ctx.world_size == 1:
            return grad_output
        grad_output = grad_output.contiguous()
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM)
        return grad_output.chunk(ctx.world_size, dim=0)[ctx.rank].contiguous()


def all_gather_with_grad(tensor):
    if _HAS_DIST_NN:
        return torch.cat(dist_nn.all_gather(tensor), dim=0)
    return AllGather.apply(tensor)


# ─────────────────────────────────────────────
# Pooling：last token（官方 Qwen3-VL-Embedding 实现）
# ─────────────────────────────────────────────

def last_token_pool(last_hidden_state: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    flipped = attention_mask.flip(dims=[1])
    last_one_pos = flipped.argmax(dim=1)
    col = attention_mask.shape[1] - last_one_pos - 1
    row = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[row, col]


# ─────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────

class Qwen3VLEmbI2ITrainer:

    def __init__(self, model, train_dataloader, optimizer, scheduler, config, local_rank=None):
        self.local_rank  = local_rank if local_rank is not None else int(os.environ.get("LOCAL_RANK", 0))
        self.world_size  = dist.get_world_size()
        self.global_rank = dist.get_rank()
        self.device      = torch.device(f"cuda:{self.local_rank}")

        self.model            = model
        self.train_dataloader = train_dataloader
        self.optimizer        = optimizer
        self.scheduler        = scheduler
        self.config           = config

        self.nesting_dims      = config['nesting_dims']
        self.temperature       = config.get('temperature', 0.07)
        self.log_interval      = config.get('log_interval', 10)
        self.output_dir        = config['output_dir']
        self.mixed_precision   = config.get('mixed_precision', True)
        self.autocast_dtype    = torch.bfloat16 if config.get('bf16', True) else torch.float16

        self.gc_num_steps  = config.get('gc_num_steps', None)
        self.use_grad_cache = self.gc_num_steps is not None and self.gc_num_steps > 1
        if self.use_grad_cache:
            eff_bs = config.get('train_batch_size', 8) * self.gc_num_steps * self.world_size
            logger.info(f"启用 GradCache，累积步数={self.gc_num_steps}，有效 batch size={eff_bs}")

        self.save_steps = config.get('save_steps', 0)  # 0 表示不做 step 级保存

        os.makedirs(self.output_dir, exist_ok=True)
        self.global_step = config.get('start_global_step', 0)

        if self.world_size > 1:
            self.model = DDP(self.model, device_ids=[self.local_rank], output_device=self.local_rank)
            logger.info(f"DDP 包装完成 (rank={self.global_rank})")

    def is_main_process(self):
        return self.global_rank == 0

    # ── 前向：不保留梯度（GradCache 阶段一）──
    def _forward_no_grad(self, inputs):
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.no_grad():
            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            pooled = last_token_pool(outputs.last_hidden_state, outputs.attention_mask)
        return pooled.detach().requires_grad_(True)

    # ── 前向：以缓存梯度反向（GradCache 阶段三）──
    def _forward_with_grad(self, inputs, cached_grad):
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        if self.mixed_precision:
            with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                outputs = self.model(**inputs)
        else:
            outputs = self.model(**inputs)
        pooled = last_token_pool(outputs.last_hidden_state, outputs.attention_mask)
        pooled.backward(cached_grad)

    # ── 普通前向 ──
    def extract_embedding(self, inputs):
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        outputs = self.model(**inputs)
        return last_token_pool(outputs.last_hidden_state, outputs.attention_mask)

    # ── MRL 对称 InfoNCE 损失 ──
    def mrl_contrastive_loss(self, emb_a, emb_b):
        batch_size = emb_a.shape[0]

        if self.world_size > 1:
            global_emb_a = all_gather_with_grad(emb_a)
            global_emb_b = all_gather_with_grad(emb_b)
            labels = torch.arange(batch_size, device=self.device) + self.global_rank * batch_size
        else:
            global_emb_a = emb_a
            global_emb_b = emb_b
            labels = torch.arange(batch_size, device=self.device)

        total_loss = 0.0
        loss_dict  = {}

        for dim in self.nesting_dims:
            a_d        = F.normalize(emb_a[:, :dim],        p=2, dim=1)
            b_d        = F.normalize(emb_b[:, :dim],        p=2, dim=1)
            global_a_d = F.normalize(global_emb_a[:, :dim], p=2, dim=1)
            global_b_d = F.normalize(global_emb_b[:, :dim], p=2, dim=1)

            sim_a2b = torch.matmul(a_d, global_b_d.T) / self.temperature
            sim_b2a = torch.matmul(b_d, global_a_d.T) / self.temperature

            loss_d = (F.cross_entropy(sim_a2b, labels) + F.cross_entropy(sim_b2a, labels)) / 2.0
            total_loss += loss_d
            loss_dict[f'loss_{dim}'] = loss_d.item()

        total_loss /= len(self.nesting_dims)
        loss_dict['total_loss'] = total_loss.item()
        return total_loss, loss_dict

    # ── 普通 train step ──
    def train_step(self, batch):
        inputs_a = batch['item_a_inputs']
        inputs_b = batch['item_b_inputs']

        if self.mixed_precision:
            with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                emb_a = self.extract_embedding(inputs_a)
                emb_b = self.extract_embedding(inputs_b)
                if self.world_size > 1:
                    dist.barrier()
                loss, loss_dict = self.mrl_contrastive_loss(emb_a, emb_b)
        else:
            emb_a = self.extract_embedding(inputs_a)
            emb_b = self.extract_embedding(inputs_b)
            if self.world_size > 1:
                dist.barrier()
            loss, loss_dict = self.mrl_contrastive_loss(emb_a, emb_b)

        loss.backward()

        if self.config.get('max_grad_norm'):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])

        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.scheduler is not None:
            self.scheduler.step()

        return loss_dict

    # ── GradCache train step ──
    def train_step_grad_cache(self, batches):
        emb_a_list, emb_b_list = [], []
        inputs_a_list, inputs_b_list = [], []

        for batch in batches:
            ia = {k: v.to(self.device) for k, v in batch['item_a_inputs'].items() if isinstance(v, torch.Tensor)}
            ib = {k: v.to(self.device) for k, v in batch['item_b_inputs'].items() if isinstance(v, torch.Tensor)}
            inputs_a_list.append(ia)
            inputs_b_list.append(ib)
            emb_a_list.append(self._forward_no_grad(ia))
            emb_b_list.append(self._forward_no_grad(ib))

        emb_a = torch.cat(emb_a_list, dim=0)
        emb_b = torch.cat(emb_b_list, dim=0)
        emb_a.retain_grad()
        emb_b.retain_grad()

        if self.world_size > 1:
            dist.barrier()

        if self.mixed_precision:
            with torch.amp.autocast(device_type='cuda', dtype=self.autocast_dtype):
                loss, loss_dict = self.mrl_contrastive_loss(emb_a, emb_b)
        else:
            loss, loss_dict = self.mrl_contrastive_loss(emb_a, emb_b)

        loss.backward()

        mini_bs = emb_a_list[0].shape[0]
        for ia, ga in zip(inputs_a_list, emb_a.grad.split(mini_bs, dim=0)):
            self._forward_with_grad(ia, ga)
        for ib, gb in zip(inputs_b_list, emb_b.grad.split(mini_bs, dim=0)):
            self._forward_with_grad(ib, gb)

        if self.config.get('max_grad_norm'):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])

        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.scheduler is not None:
            self.scheduler.step()

        return loss_dict

    # ── Epoch ──
    def train_epoch(self, epoch):
        self.model.train()

        if hasattr(self.train_dataloader.sampler, 'set_epoch'):
            self.train_dataloader.sampler.set_epoch(epoch)

        if self.world_size > 1:
            dist.barrier()

        epoch_metrics = {f'loss_{dim}': 0.0 for dim in self.nesting_dims}
        epoch_metrics['total_loss'] = 0.0
        optimizer_steps = 0
        epoch_start = time.time()

        pbar = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}") if self.is_main_process() else self.train_dataloader

        if self.use_grad_cache:
            gc_n = self.gc_num_steps
            pending = []

            for batch in pbar:
                pending.append(batch)
                if len(pending) < gc_n:
                    continue

                t0 = time.time()
                loss_dict = self.train_step_grad_cache(pending)
                pending = []
                self.global_step += 1
                optimizer_steps += 1

                for k in loss_dict:
                    epoch_metrics[k] += loss_dict[k]

                if self.is_main_process() and isinstance(pbar, tqdm):
                    pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})

                if self.global_step % self.log_interval == 0:
                    self._log_step(loss_dict, time.time() - t0)

                if self.save_steps > 0 and self.global_step % self.save_steps == 0 and self.is_main_process():
                    self._save_step_checkpoint()

            if pending:
                loss_dict = self.train_step_grad_cache(pending)
                self.global_step += 1
                optimizer_steps += 1
                for k in loss_dict:
                    epoch_metrics[k] += loss_dict[k]
        else:
            for batch in pbar:
                t0 = time.time()
                loss_dict = self.train_step(batch)
                self.global_step += 1
                optimizer_steps += 1

                for k in loss_dict:
                    epoch_metrics[k] += loss_dict[k]

                if self.is_main_process() and isinstance(pbar, tqdm):
                    pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})

                if self.global_step % self.log_interval == 0:
                    self._log_step(loss_dict, time.time() - t0)

                if self.save_steps > 0 and self.global_step % self.save_steps == 0 and self.is_main_process():
                    self._save_step_checkpoint()

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_metrics['total_loss'] / max(optimizer_steps, 1)
        logger.info(f"Epoch {epoch+1} 完成: 耗时={epoch_time/60:.2f}min, 平均损失={avg_loss:.4f}, 优化步数={optimizer_steps}")

    def _log_step(self, loss_dict, step_time):
        logger.info(f"Step {self.global_step}: total_loss={loss_dict['total_loss']:.4f}, "
                    f"lr={self.optimizer.param_groups[0]['lr']:.2e}, time={step_time:.2f}s")
        for dim in self.nesting_dims:
            logger.info(f"  loss_{dim}={loss_dict[f'loss_{dim}']:.4f}")

    def train(self, num_epochs, start_epoch=0):
        logger.info("="*60)
        logger.info("开始 Qwen3-VL-Embedding I2I 对比训练")
        logger.info(f"  Epochs: {num_epochs}, start_epoch: {start_epoch}, World Size: {self.world_size}")
        logger.info(f"  MRL dims: {self.nesting_dims}, Temperature: {self.temperature}")
        logger.info(f"  GradCache: {self.use_grad_cache}, gc_num_steps: {self.gc_num_steps}")
        logger.info(f"  save_steps: {self.save_steps}")
        logger.info("="*60)

        if self.world_size > 1:
            dist.barrier()

        for epoch in range(start_epoch, num_epochs):
            self.train_epoch(epoch)

            if self.is_main_process():
                self.save_epoch_checkpoint(epoch)

            if self.world_size > 1:
                dist.barrier()

        if self.is_main_process():
            logger.info("训练完成!")

    def get_unwrapped_model(self):
        m = self.model
        return m.module if hasattr(m, 'module') else m

    def _save_step_checkpoint(self):
        """Step 级 checkpoint：只保存 LoRA 权重，用于中间产物推理评估。使用原子写入防止文件损坏。"""
        checkpoint_dir = os.path.join(self.output_dir, f'checkpoint_step{self.global_step}')
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 先写临时目录，完成后原子 rename
        tmp_dir = checkpoint_dir + '.tmp'
        os.makedirs(tmp_dir, exist_ok=True)
        self.get_unwrapped_model().save_pretrained(tmp_dir)
        # 原子替换
        if os.path.exists(checkpoint_dir):
            import shutil
            shutil.rmtree(checkpoint_dir)
        os.rename(tmp_dir, checkpoint_dir)

        torch.cuda.empty_cache()
        logger.info(f"✓ Step checkpoint 已保存: {checkpoint_dir}")

    def save_epoch_checkpoint(self, epoch):
        """Epoch 级 checkpoint：保存 LoRA 权重 + 完整训练状态，用于断点续训。"""
        checkpoint_dir = os.path.join(
            self.output_dir, f'checkpoint_epoch{epoch+1}_step{self.global_step}'
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        # LoRA 权重
        self.get_unwrapped_model().save_pretrained(checkpoint_dir)

        # 训练状态（原子写入）
        state = {
            'epoch': epoch,
            'global_step': self.global_step,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'config': self.config,
        }
        state_path = os.path.join(checkpoint_dir, 'training_state.pt')
        tmp_path = state_path + '.tmp'
        torch.save(state, tmp_path)
        os.replace(tmp_path, state_path)

        torch.cuda.empty_cache()
        logger.info(f"✓ Epoch checkpoint 已保存: {checkpoint_dir}")

    def cleanup(self):
        if dist.is_initialized():
            dist.destroy_process_group()
