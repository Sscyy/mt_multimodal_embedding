import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import json
from datetime import datetime


class MultiModalTrainer:
    """
    多模态模型训练器，支持 MRL 模块
    """

    def __init__(
        self,
        model,
        processor,
        train_dataloader,
        val_dataloader=None,
        optimizer=None,
        scheduler=None,
        device="cuda",
        output_dir="./output",
        log_dir="./logs",
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
        log_interval=10,
        save_interval=1000,
        mixed_precision=True
    ):
        """
        Args:
            model: 训练模型（可以是 MRLWrapper 或普通模型）
            processor: 数据处理器
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器（可选）
            optimizer: 优化器
            scheduler: 学习率调度器（可选）
            device: 设备
            output_dir: 输出目录
            log_dir: 日志目录
            gradient_accumulation_steps: 梯度累积步数
            max_grad_norm: 梯度裁剪阈值
            log_interval: 日志打印间隔
            save_interval: 模型保存间隔
            mixed_precision: 是否使用混合精度训练
        """
        self.model = model
        self.processor = processor
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = output_dir
        self.log_dir = log_dir
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.mixed_precision = mixed_precision

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # 混合精度训练
        self.scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

        # 训练状态
        self.global_step = 0
        self.epoch = 0

        # 日志文件
        self.log_file = os.path.join(log_dir, f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")

    def train_epoch(self):
        """训练一个 epoch"""
        self.model.train()
        epoch_loss = 0.0
        epoch_lm_loss = 0.0
        epoch_mrl_loss = 0.0

        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch}")

        for step, batch in enumerate(progress_bar):
            # 将数据移到设备上
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # 前向传播
            if self.mixed_precision:
                with torch.cuda.amp.autocast():
                    outputs = self.model(**batch)
                    loss = outputs['loss'] / self.gradient_accumulation_steps
            else:
                outputs = self.model(**batch)
                loss = outputs['loss'] / self.gradient_accumulation_steps

            # 反向传播
            if self.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # 梯度累积
            if (step + 1) % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                if self.mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                # 更新参数
                if self.mixed_precision:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                # 学习率调度
                if self.scheduler is not None:
                    self.scheduler.step()

                # 清空梯度
                self.optimizer.zero_grad()

                self.global_step += 1

            # 累积损失
            epoch_loss += outputs['loss'].item()
            if 'lm_loss' in outputs and outputs['lm_loss'] is not None:
                epoch_lm_loss += outputs['lm_loss'].item()
            if 'mrl_loss' in outputs and outputs['mrl_loss'] is not None:
                epoch_mrl_loss += outputs['mrl_loss'].item()

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f"{outputs['loss'].item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"
            })

            # 日志记录
            if self.global_step % self.log_interval == 0:
                self.log_metrics(outputs['loss_dict'])

            # 保存模型
            if self.global_step % self.save_interval == 0:
                self.save_checkpoint()

        # 计算平均损失
        avg_loss = epoch_loss / len(self.train_dataloader)
        avg_lm_loss = epoch_lm_loss / len(self.train_dataloader) if epoch_lm_loss > 0 else 0.0
        avg_mrl_loss = epoch_mrl_loss / len(self.train_dataloader) if epoch_mrl_loss > 0 else 0.0

        return {
            'avg_loss': avg_loss,
            'avg_lm_loss': avg_lm_loss,
            'avg_mrl_loss': avg_mrl_loss
        }

    def validate(self):
        """验证模型"""
        if self.val_dataloader is None:
            return None

        self.model.eval()
        val_loss = 0.0
        val_lm_loss = 0.0
        val_mrl_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validation"):
                # 将数据移到设备上
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                # 前向传播
                outputs = self.model(**batch)

                val_loss += outputs['loss'].item()
                if 'lm_loss' in outputs and outputs['lm_loss'] is not None:
                    val_lm_loss += outputs['lm_loss'].item()
                if 'mrl_loss' in outputs and outputs['mrl_loss'] is not None:
                    val_mrl_loss += outputs['mrl_loss'].item()

        # 计算平均损失
        avg_val_loss = val_loss / len(self.val_dataloader)
        avg_val_lm_loss = val_lm_loss / len(self.val_dataloader) if val_lm_loss > 0 else 0.0
        avg_val_mrl_loss = val_mrl_loss / len(self.val_dataloader) if val_mrl_loss > 0 else 0.0

        return {
            'avg_val_loss': avg_val_loss,
            'avg_val_lm_loss': avg_val_lm_loss,
            'avg_val_mrl_loss': avg_val_mrl_loss
        }

    def train(self, num_epochs):
        """训练多个 epoch"""
        print(f"开始训练，共 {num_epochs} 个 epoch")
        print(f"总训练步数: {len(self.train_dataloader) * num_epochs // self.gradient_accumulation_steps}")

        for epoch in range(num_epochs):
            self.epoch = epoch

            # 训练
            train_metrics = self.train_epoch()
            print(f"\nEpoch {epoch} 训练完成:")
            print(f"  - 平均损失: {train_metrics['avg_loss']:.4f}")
            print(f"  - 平均 LM 损失: {train_metrics['avg_lm_loss']:.4f}")
            print(f"  - 平均 MRL 损失: {train_metrics['avg_mrl_loss']:.4f}")

            # 验证
            if self.val_dataloader is not None:
                val_metrics = self.validate()
                print(f"  - 验证损失: {val_metrics['avg_val_loss']:.4f}")
                print(f"  - 验证 LM 损失: {val_metrics['avg_val_lm_loss']:.4f}")
                print(f"  - 验证 MRL 损失: {val_metrics['avg_val_mrl_loss']:.4f}")

            # 每个 epoch 结束保存一次
            self.save_checkpoint(epoch_end=True)

        print("训练完成！")

    def log_metrics(self, loss_dict):
        """记录训练指标"""
        log_data = {
            'global_step': self.global_step,
            'epoch': self.epoch,
            'lr': self.optimizer.param_groups[0]['lr'],
            **loss_dict
        }

        # 写入日志文件
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_data) + '\n')

    def save_checkpoint(self, epoch_end=False):
        """保存模型检查点"""
        if epoch_end:
            checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-epoch-{self.epoch}")
        else:
            checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-step-{self.global_step}")

        os.makedirs(checkpoint_dir, exist_ok=True)

        # 保存模型
        # 如果是 MRLWrapper，需要分别保存 base_model 和 mrl_head
        if hasattr(self.model, 'base_model'):
            # 保存 PEFT 模型
            self.model.base_model.save_pretrained(checkpoint_dir)
            # 保存 MRL head
            torch.save(
                self.model.mrl_head.state_dict(),
                os.path.join(checkpoint_dir, "mrl_head.pt")
            )
        else:
            # 保存普通 PEFT 模型
            self.model.save_pretrained(checkpoint_dir)

        # 保存优化器状态
        torch.save(
            {
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict() if self.scheduler is not None else None,
                'global_step': self.global_step,
                'epoch': self.epoch
            },
            os.path.join(checkpoint_dir, "training_state.pt")
        )

        print(f"✓ 检查点已保存到: {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir):
        """加载模型检查点"""
        # 加载模型
        if hasattr(self.model, 'base_model'):
            # 加载 PEFT 模型
            from peft import PeftModel
            self.model.base_model = PeftModel.from_pretrained(
                self.model.base_model.base_model,
                checkpoint_dir
            )
            # 加载 MRL head
            mrl_head_path = os.path.join(checkpoint_dir, "mrl_head.pt")
            if os.path.exists(mrl_head_path):
                self.model.mrl_head.load_state_dict(torch.load(mrl_head_path))
        else:
            # 加载普通 PEFT 模型
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model.base_model,
                checkpoint_dir
            )

        # 加载训练状态
        training_state_path = os.path.join(checkpoint_dir, "training_state.pt")
        if os.path.exists(training_state_path):
            state = torch.load(training_state_path)
            self.optimizer.load_state_dict(state['optimizer'])
            if self.scheduler is not None and state['scheduler'] is not None:
                self.scheduler.load_state_dict(state['scheduler'])
            self.global_step = state['global_step']
            self.epoch = state['epoch']

        print(f"✓ 检查点已从 {checkpoint_dir} 加载")
