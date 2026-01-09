import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import json
from datetime import datetime
import logging
import time

logger = logging.getLogger('training')

class MRLContrastiveTrainer:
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
        nesting_dims=[16, 32, 64, 128, 256, 512, 1024],  # MRL 嵌套维度
        temperature=0.07,
        log_interval=10,
        save_interval=500,
        mixed_precision=True,
        evaluator = None,
        eval_dataloader=None,
        eval_interval=0.1,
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
        self.scaler = torch.amp.GradScaler(device='cuda') if mixed_precision else None
        self.evaluator = evaluator
        self.eval_dataloader = eval_dataloader
        self.eval_interval = eval_interval
        self.eval_step_interval = int(len(dataloader) * eval_interval)
        # 创建目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.output_dir = output_dir
        self.log_file = os.path.join(log_dir, f'train_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl')
        
        self.global_step = 0
    
    def extract_embedding(self, inputs):
        """提取 embedding 并通过 MRL Head"""
        try:
            # 移到 GPU
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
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
        
            embeddings = self.mrl_head(pooled)  # [B, max_dim]
            return embeddings
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"✗ GPU 显存不足 (extract_embedding): {e}")
            logger.error(f"  当前显存: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")
            logger.error(f"  已预留: {torch.cuda.memory_reserved()/1024**3:.2f} GiB")
            raise
        except Exception as e:
            logger.error(f"✗ extract_embedding 失败: {e}")
            logger.error(f"  inputs keys: {inputs.keys()}")
            logger.error(f"  inputs shapes: {[v.shape for v in inputs.values() if hasattr(v, 'shape')]}")
            raise
    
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
        try:
            image_inputs = batch['image_inputs']
            text_inputs = batch['text_inputs']
        
            # 提取 embedding
            if self.mixed_precision:
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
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
            self.optimizer.step()
        
            if self.scheduler is not None:
                self.scheduler.step()
        
            return loss_dict
        except Exception as e:
            logger.error(f"✗ 训练步骤失败 (Step {self.global_step}): {e}")
            logger.error(f"  Batch keys: {batch.keys()}")
            raise
        
    def train(self, num_epochs):

        logger.info("开始训练") 

        logger.info("训练配置:")
        logger.info(f"  - 总 Epoch 数: {num_epochs}")
        logger.info(f"  - 每 Epoch Batch 数: {len(self.dataloader)}")
        logger.info(f"  - 总训练步数: {num_epochs * len(self.dataloader)}")
        logger.info(f"  - Batch Size: {self.dataloader.batch_size}")
        logger.info(f"  - 总样本数: {len(self.dataloader.dataset):,}")
        
        self.model.train()
        self.mrl_head.train()
        
        for epoch in range(num_epochs):
        
            logger.info(f"Epoch {epoch+1}/{num_epochs}")

            epoch_start_time = time.time()

            epoch_metrics = {f'loss_{dim}': 0 for dim in self.nesting_dims}
            epoch_metrics['total_loss'] = 0
            epoch_metrics['i2t_acc'] = 0
            epoch_metrics['t2i_acc'] = 0
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}")
            
            for batch_idx, batch in enumerate(pbar):
                step_start_time = time.time()
                metrics = self.train_step(batch)
                step_time = time.time() - step_start_time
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
                    logger.info(f"Step {self.global_step}:")
                    logger.info(f"one batch 总损失: {metrics['total_loss']:.4f}")
                    for dim in self.nesting_dims:
                        logger.info(f"  - {dim}维损失: {metrics[f'loss_{dim}']:.4f}")
                    logger.info(f"one batch Image→Text 准确率: {metrics.get('i2t_acc', 0):.4f}")
                    logger.info(f"one batch Text→Image 准确率: {metrics.get('t2i_acc', 0):.4f}")
                    logger.info(f"  - 学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
                    logger.info(f"  - Step 耗时: {step_time:.2f}s")

                # 📌 定期评估
                if self.evaluator and self.eval_dataloader:
                    if self.global_step % self.eval_step_interval == 0:
                        try:
                            logger.info("")
                            logger.info(f"触发评估 (Step {self.global_step}, Epoch {epoch + batch_idx/len(self.dataloader):.2f})")
                        
                            # 评估
                            eval_metrics = self.evaluator.evaluate(
                                self.model,
                                self.mrl_head,
                                self.eval_dataloader,
                                self.device
                            )
                            # 输出结果
                            self.evaluator.log_metrics(eval_metrics, step=self.global_step)
                        
                            # 切回训练模式
                            self.model.train()
                            self.mrl_head.train()
                        except Exception as e:
                            logger.error(f"✗ 评估失败 (Step {self.global_step}): {e}")
                            logger.error("继续训练...")
                            self.model.train()
                            self.mrl_head.train()
   
                
                # 保存模型
                if self.global_step % self.save_interval == 0:
                    logger.info(f"保存模型检查点 (Step {self.global_step})...")
                    self.save_checkpoint(epoch, batch_idx)
            
            # Epoch 统计
            epoch_time = time.time() - epoch_start_time
            num_batches = len(self.dataloader)

            logger.info(f"Epoch {epoch+1} 完成:")
            logger.info(f"  - 总耗时: {epoch_time/60:.2f}min")
            logger.info(f"  - 平均 Step 耗时: {epoch_time/num_batches:.2f}s")
            logger.info(f"  - 吞吐量: {len(self.dataloader.dataset)/epoch_time:.2f} samples/s")
            logger.info(f"  - 平均总损失: {epoch_metrics['total_loss']/num_batches:.4f}")

            for dim in self.nesting_dims:
                logger.info(f" 平均{dim}维损失: {epoch_metrics[f'loss_{dim}']/num_batches:.4f}")
            logger.info(f" 一个epoch的Image→Text 准确率: {epoch_metrics['i2t_acc']/num_batches:.4f}")
            logger.info(f" 一个epoch的Text→Image 准确率: {epoch_metrics['t2i_acc']/num_batches:.4f}")
            
            # 每个 epoch 
            logger.info(f"保存 Epoch {epoch+1} 检查点...")
            self.save_checkpoint(epoch, -1)
        
        logger.info("训练完成!")
        logger.info(f"最终模型保存在: {self.output_dir}")
        logger.info(f"训练日志保存在: {self.log_file}")
    
    def save_checkpoint(self, epoch, batch_idx):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.output_dir, f'checkpoint_epoch{epoch+1}_step{self.global_step}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        try:
            # 保存模型
            self.model.save_pretrained(checkpoint_dir)
            torch.save(
                self.mrl_head.state_dict(),
                os.path.join(checkpoint_dir, 'mrl_head.pt')
            )
            
            logger.info(f"✓ 模型检查点已保存: {checkpoint_dir}")
            
        except Exception as e:
            logger.error(f"✗ 模型检查点保存失败: {e}")            