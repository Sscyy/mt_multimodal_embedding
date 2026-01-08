import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import json
from datetime import datetime


class MRLContrastiveTrainer:
    """
    MRL + 图文对比学习训练器
    """
    
    def __init__(
        self,
        model,
        mrl_head,  # MRL Head (线性投影层)
        dataloader,
        optimizer,
        scheduler,
        device='cuda',
        output_dir='./output',
        log_dir='./logs',
        nesting_dims=[128, 256, 512, 1024],  # MRL 嵌套维度
        temperature=0.07,
        log_interval=10,
        save_interval=500,
        mixed_precision=True
    ):
        self.model = model
        self.mrl_head = mrl_head
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.nesting_dims = nesting_dims
        self.temperature = temperature
        self.log_interval = log_interval
        self.save_interval = save_interval
        
        # 混合精度
        self.mixed_precision = mixed_precision
        self.scaler = torch.cuda.amp.GradScaler() if mixed_precision else None
        
        # 创建目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.output_dir = output_dir
        self.log_file = os.path.join(log_dir, f'train_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl')
        
        self.global_step = 0
    
    def extract_embedding(self, inputs):
        """提取 embedding 并通过 MRL Head"""
        # 移到 GPU
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        
        # 前向传播
        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True
        )
        
        # 最后一层 hidden state
        last_hidden_state = outputs.hidden_states[-1]  # [B, L, D]
        
        # Mean pooling
        attention_mask = inputs['attention_mask']
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
        
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        pooled = sum_embeddings / sum_mask  # [B, D]
        
        # 通过 MRL Head (投影到固定维度)
        embeddings = self.mrl_head(pooled)  # [B, max_dim]
        
        return embeddings
    
    def mrl_contrastive_loss(self, image_embeddings, text_embeddings):
        """
        MRL 对比学习损失
        对每个嵌套维度分别计算对比学习损失
        """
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
            
            # 累加 (权重为 1)
            total_loss += loss_d
            loss_dict[f'loss_{dim}'] = loss_d.item()
            
            # 计算准确率
            if dim == self.nesting_dims[-1]:  # 只在最大维度计算准确率
                i2t_acc = (similarity.argmax(dim=1) == labels).float().mean()
                t2i_acc = (similarity.argmax(dim=0) == labels).float().mean()
                loss_dict['i2t_acc'] = i2t_acc.item()
                loss_dict['t2i_acc'] = t2i_acc.item()
        
        # 平均
        total_loss = total_loss / len(self.nesting_dims)
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def train_step(self, batch):
        """单步训练"""
        image_inputs = batch['image_inputs']
        text_inputs = batch['text_inputs']
        
        # 提取 embedding
        if self.mixed_precision:
            with torch.cuda.amp.autocast():
                image_embeddings = self.extract_embedding(image_inputs)
                text_embeddings = self.extract_embedding(text_inputs)
                loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
        else:
            image_embeddings = self.extract_embedding(image_inputs)
            text_embeddings = self.extract_embedding(text_inputs)
            loss, loss_dict = self.mrl_contrastive_loss(image_embeddings, text_embeddings)
        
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
        
        return loss_dict
    
    def train(self, num_epochs):
        """训练主循环"""
        print(f"开始训练，共 {num_epochs} 个 epoch")
        print(f"每个 epoch 有 {len(self.dataloader)} 个 batch")
        print(f"MRL 嵌套维度: {self.nesting_dims}")
        
        self.model.train()
        self.mrl_head.train()
        
        for epoch in range(num_epochs):
            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*80}")
            
            epoch_metrics = {f'loss_{dim}': 0 for dim in self.nesting_dims}
            epoch_metrics['total_loss'] = 0
            epoch_metrics['i2t_acc'] = 0
            epoch_metrics['t2i_acc'] = 0
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}")
            
            for batch_idx, batch in enumerate(pbar):
                metrics = self.train_step(batch)
                
                # 累加指标
                for key in metrics:
                    epoch_metrics[key] += metrics[key]
                
                self.global_step += 1
                
                # 更新进度条
                pbar.set_postfix({
                    'loss': f"{metrics['total_loss']:.4f}",
                    'i2t_acc': f"{metrics.get('i2t_acc', 0):.3f}",
                })
                
                # 记录日志
                if self.global_step % self.log_interval == 0:
                    log_dict = {
                        'epoch': epoch + 1,
                        'step': self.global_step,
                        'lr': self.optimizer.param_groups[0]['lr'],
                    }
                    log_dict.update(metrics)
                    
                    with open(self.log_file, 'a') as f:
                        f.write(json.dumps(log_dict) + '\n')
                
                # 保存模型
                if self.global_step % self.save_interval == 0:
                    self.save_checkpoint(epoch, batch_idx)
            
            # Epoch 统计
            num_batches = len(self.dataloader)
            print(f"\nEpoch {epoch+1} 平均指标:")
            print(f"  总损失: {epoch_metrics['total_loss']/num_batches:.4f}")
            for dim in self.nesting_dims:
                print(f"  {dim}维损失: {epoch_metrics[f'loss_{dim}']/num_batches:.4f}")
            print(f"  Image→Text 准确率: {epoch_metrics['i2t_acc']/num_batches:.3f}")
            print(f"  Text→Image 准确率: {epoch_metrics['t2i_acc']/num_batches:.3f}")
            
            # 每个 epoch 结束保存
            self.save_checkpoint(epoch, -1)
        
        print(f"\n{'='*80}")
        print("训练完成!")
        print(f"{'='*80}")
    
    def save_checkpoint(self, epoch, batch_idx):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, f'checkpoint_epoch{epoch+1}_step{self.global_step}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 保存模型和 MRL Head
        self.model.save_pretrained(checkpoint_dir)
        torch.save(self.mrl_head.state_dict(), os.path.join(checkpoint_dir, 'mrl_head.pt'))
        
        print(f"  ✓ 模型已保存到: {checkpoint_dir}")