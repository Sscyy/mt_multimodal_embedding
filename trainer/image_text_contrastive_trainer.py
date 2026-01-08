# trainer/contrastive_trainer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import json
from datetime import datetime


class ContrastiveTrainer:
    def __init__(
        self,
        model,
        dataloader,
        optimizer,
        scheduler,
        device='cuda',
        output_dir='./output',
        log_dir='./logs',
        temperature=0.07,  # 对比学习温度
        log_interval=10,
        save_interval=500,
        mixed_precision=True
    ):
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.temperature = temperature
        self.log_interval = log_interval
        self.save_interval = save_interval
        
        # 混合精度
        self.mixed_precision = mixed_precision
        if mixed_precision:
            self.scaler = torch.amp.GradScaler(device='cuda')
        else:
            self.scaler = None
        
        # 创建目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.output_dir = output_dir
        self.log_file = os.path.join(log_dir, f'train_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl')
        
        self.global_step = 0
    
    def extract_embedding(self, inputs):
        """
        提取 embedding (mean pooling)
        """
        # 移到 GPU
        inputs = {k: v.to(self.device) for k, v in inputs.items() }
        
        if hasattr(self.model, 'base_model'):
            # MRLWrapper 的情况
            model_to_use = self.model.base_model
        else:
            # 普通模型的情况
            model_to_use = self.model
        # 前向传播
        outputs = model_to_use(
            **inputs,
            output_hidden_states=True,
            return_dict=True
        )
        
        # 提取最后一层
        last_hidden_state = outputs.hidden_states[-1]  # [B, L, D]
        
        # Mean pooling (考虑 attention_mask)
        attention_mask = inputs['attention_mask']       # [B, L]
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size())     
        mask_expanded = mask_expanded.to(last_hidden_state.dtype) 
        
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask  # [B, D]
        
        # L2 归一化
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings
    
    def contrastive_loss(self, image_embeddings, text_embeddings):
        """
        对比学习损失 (InfoNCE)
        
        Args:
            image_embeddings: [B, D]
            text_embeddings: [B, D]
        
        Returns:
            loss: 标量
        """
        batch_size = image_embeddings.shape[0]
        
        # 计算相似度矩阵 [B, B]
        similarity = torch.matmul(image_embeddings, text_embeddings.T) / self.temperature
        
        # 标签: 对角线为正样本
        labels = torch.arange(batch_size, device=self.device)
        
        # Image-to-Text 损失
        loss_i2t = F.cross_entropy(similarity, labels)
        
        # Text-to-Image 损失
        loss_t2i = F.cross_entropy(similarity.T, labels)
        
        # 总损失
        loss = (loss_i2t + loss_t2i) / 2.0
        
        return loss, similarity
    
    def train_step(self, batch):
        """
        单步训练
        """
        image_inputs = batch['image_inputs']
        text_inputs = batch['text_inputs']
        
        # 提取 embedding
        if self.mixed_precision:
            with torch.amp.autocast(device_type='cuda'):
                image_embeddings = self.extract_embedding(image_inputs)
                text_embeddings = self.extract_embedding(text_inputs)
                
                # 计算损失
                loss, similarity = self.contrastive_loss(image_embeddings, text_embeddings)
        else:
            image_embeddings = self.extract_embedding(image_inputs)
            text_embeddings = self.extract_embedding(text_inputs)
            loss, similarity = self.contrastive_loss(image_embeddings, text_embeddings)
        
        # 反向传播
        self.optimizer.zero_grad()
        
        if self.mixed_precision:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()
        
        if self.scheduler is not None:
            self.scheduler.step()
        
        # 计算准确率 (对角线最大的比例)
        batch_size = similarity.shape[0]
        i2t_acc = (similarity.argmax(dim=1) == torch.arange(batch_size, device=self.device)).float().mean()
        t2i_acc = (similarity.argmax(dim=0) == torch.arange(batch_size, device=self.device)).float().mean()
        
        return {
            'loss': loss.item(),
            'i2t_acc': i2t_acc.item(),
            't2i_acc': t2i_acc.item(),
        }
    
    def train(self, num_epochs):
 
        print(f"每个 epoch 有 {len(self.dataloader)} 个 batch")
        
        self.model.train()
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            
            epoch_loss = 0
            epoch_i2t_acc = 0
            epoch_t2i_acc = 0
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}")
            
            for batch_idx, batch in enumerate(pbar):
                # 训练一步
                metrics = self.train_step(batch)
                
                epoch_loss += metrics['loss']
                epoch_i2t_acc += metrics['i2t_acc']
                epoch_t2i_acc += metrics['t2i_acc']
                
                self.global_step += 1
                
                # 更新进度条
                pbar.set_postfix({
                    'loss': f"{metrics['loss']:.4f}",
                    'i2t_acc': f"{metrics['i2t_acc']:.3f}",
                    't2i_acc': f"{metrics['t2i_acc']:.3f}",
                })
                
                # 记录日志
                if self.global_step % self.log_interval == 0:
                    log_dict = {
                        'epoch': epoch + 1,
                        'step': self.global_step,
                        'loss': metrics['loss'],
                        'i2t_acc': metrics['i2t_acc'],
                        't2i_acc': metrics['t2i_acc'],
                        'lr': self.optimizer.param_groups[0]['lr'],
                    }
                    
                    with open(self.log_file, 'a') as f:
                        f.write(json.dumps(log_dict) + '\n')
                
                # 保存模型
                if self.global_step % self.save_interval == 0:
                    self.save_checkpoint(epoch, batch_idx)
            
            # Epoch 统计
            avg_loss = epoch_loss / len(self.dataloader)
            avg_i2t_acc = epoch_i2t_acc / len(self.dataloader)
            avg_t2i_acc = epoch_t2i_acc / len(self.dataloader)
            
            print(f"\nEpoch {epoch+1} 完成:")
            print(f"  平均损失: {avg_loss:.4f}")
            print(f"  Image→Text 准确率: {avg_i2t_acc:.3f}")
            print(f"  Text→Image 准确率: {avg_t2i_acc:.3f}")
            
            # 每个 epoch 结束保存
            self.save_checkpoint(epoch, -1)
        
        print(f"\n{'='*80}")
        print("训练完成!")
        print(f"{'='*80}")
    
    def save_checkpoint(self, epoch, batch_idx):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, f'checkpoint_epoch{epoch+1}_step{self.global_step}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 保存模型
        self.model.save_pretrained(checkpoint_dir)
        
        print(f"  ✓ 模型已保存到: {checkpoint_dir}")