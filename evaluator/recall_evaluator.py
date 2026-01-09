import torch
import torch.nn.functional as F
from tqdm import tqdm
import logging

logger = logging.getLogger('training')

class RecallEvaluator:
    
    def __init__(self, nesting_dims, k_values=[1, 5, 10, 20]):
        """
            k_values: 要计算的召回数
        """
        self.nesting_dims = nesting_dims
        self.k_values = k_values
    
    def extract_embeddings(self, model, mrl_head, dataloader, device='cuda'):
        model.eval()
        mrl_head.eval()
        
        image_embeddings = []
        text_embeddings = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="提取 embeddings", leave=False):
                # 提取图像 embedding
                image_inputs = {k: v.to(device) for k, v in batch['image_inputs'].items() 
                               if isinstance(v, torch.Tensor)}
                
                outputs = model(**image_inputs, output_hidden_states=True, return_dict=True)
                last_hidden = outputs.hidden_states[-1]
                
                # Mean pooling
                mask = image_inputs['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).to(last_hidden.dtype)
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                
                # 通过 MRL Head
                img_emb = mrl_head(pooled)
                image_embeddings.append(img_emb.cpu())
                
                # 提取文本 embedding
                text_inputs = {k: v.to(device) for k, v in batch['text_inputs'].items() 
                              if isinstance(v, torch.Tensor)}
                
                outputs = model(**text_inputs, output_hidden_states=True, return_dict=True)
                last_hidden = outputs.hidden_states[-1]
                
                mask = text_inputs['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).to(last_hidden.dtype)
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                
                txt_emb = mrl_head(pooled)
                text_embeddings.append(txt_emb.cpu())
        
        # 拼接所有 batch
        image_embeddings = torch.cat(image_embeddings, dim=0)  # [N, D]
        text_embeddings = torch.cat(text_embeddings, dim=0)    # [N, D]
        
        return image_embeddings, text_embeddings
    
    def compute_recall_at_k(self, similarity_matrix, k):
        """
        计算 Recall@K
        Args:
            similarity_matrix: [N, N] 相似度矩阵
            k: K 值
        Returns:
            recall: Recall@K 值 (平均过的, 0至1之间)
        """
        N = similarity_matrix.shape[0]
        
        # 获取 top-k 索引
        _, topk_indices = similarity_matrix.topk(k, dim=1)  # [N, k]
        
        # 正确答案是对角线（每个样本对应自己）
        correct = torch.arange(N).unsqueeze(1)  # [N, 1]
        
        # 检查正确答案是否在 top-k 中
        recall = (topk_indices == correct).any(dim=1).float().mean().item()
        
        return recall
    
    def evaluate(self, model, mrl_head, dataloader, device='cuda'):
        """
        Returns:
            metrics: dict, 包含所有维度的所有指标
        """

        logger.info("开始评估 Recall@K")
        
        # 提取 embeddings
        image_embeddings, text_embeddings = self.extract_embeddings(
            model, mrl_head, dataloader, device
        )
        
        N = image_embeddings.shape[0]
        
        all_metrics = {}
        
        # 对每个 MRL 维度评估
        for dim in self.nesting_dims:
            # 切片到当前维度
            img_emb = image_embeddings[:, :dim]  # [N, dim]
            txt_emb = text_embeddings[:, :dim]   # [N, dim]
            
            # 归一化
            img_emb = F.normalize(img_emb, p=2, dim=1)
            txt_emb = F.normalize(txt_emb, p=2, dim=1)
            
            # 计算相似度矩阵 [N, N]
            similarity = torch.matmul(img_emb, txt_emb.T)
            
            sum_recalls = {}
            # 计算 Image → Text Recall
            i2t_recalls = {}
            for k in self.k_values:
                if k <= N:
                    recall = self.compute_recall_at_k(similarity, k)
                    i2t_recalls[f'R@{k}'] = recall
                    sum_recalls[f'R@{k}'] = recall
            # 计算 Text → Image Recall
            t2i_recalls = {}
            for k in self.k_values:
                if k <= N:
                    recall = self.compute_recall_at_k(similarity.T, k)
                    t2i_recalls[f'R@{k}'] = recall
                    sum_recalls[f'R@{k}'] += recall
            
            # 计算平均

            mean_recall = sum(list(i2t_recalls.values()) + list(t2i_recalls.values())) / (2 * len(self.k_values))
            
            # 保存结果
            all_metrics[f'dim_{dim}'] = {
                'i2t': i2t_recalls,
                't2i': t2i_recalls,
                'sum_recall':sum_recalls,
                'mean': mean_recall
            }
        
        # 计算所有维度的平均
        overall_mean = sum(m['mean'] for m in all_metrics.values()) / len(self.nesting_dims)
        all_metrics['overall_mean'] = overall_mean
        
        logger.info("✓ 评估完成")
        
        return all_metrics
    
    def log_metrics(self, metrics, step=None, epoch=None):

        logger.info("="*80)
        if step is not None:
            logger.info(f"Recall@K 评估结果 (Step {step})")
        elif epoch is not None:
            logger.info(f"Recall@K 评估结果 (Epoch {epoch})")
        else:
            logger.info("Recall@K 评估结果")
        logger.info("="*80)
        
        for dim_key, dim_metrics in metrics.items():
            if dim_key == 'overall_mean':
                continue
            
            dim = dim_key.split('_')[1]
            logger.info(f"\n维度 {dim}:")
            
            # Image → Text
            logger.info("  Image → Text:")
            for k, v in dim_metrics['i2t'].items():
                logger.info(f"    {k}: {v:.4f}")
            
            # Text → Image
            logger.info("  Text → Image:")
            for k, v in dim_metrics['t2i'].items():
                logger.info(f"    {k}: {v:.4f}")

            logger.info('双向平均')
            for k, v in dim_metrics['sum_recall'].items():
                logger.info(f"    {k}: {v/2:.4f}") 
            
            # Mean
            logger.info(f"  Mean: {dim_metrics['mean']:.4f}")
        
        logger.info(f"\n所有维度平均: {metrics['overall_mean']:.4f}")
        logger.info("="*80)