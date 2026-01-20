import torch
import torch.nn.functional as F
from tqdm import tqdm
import logging

logger = logging.getLogger('training')

class RecallEvaluator:
    
    def __init__(self, nesting_dims, k_values=[1, 5, 10, 20]):
        """
        Args:
            nesting_dims: MRL 嵌套维度列表
            k_values: 要计算的召回数 (top-k)
        """
        self.nesting_dims = nesting_dims
        self.k_values = k_values
    
    def extract_batch_embeddings(self, model, batch, device='cuda'):
        """提取 batch 的 pooled embeddings (不再使用 MRL Head)"""
        # 提取图像 embedding
        image_inputs = {k: v.to(device) for k, v in batch['image_inputs'].items()
                       if isinstance(v, torch.Tensor)}
        
        outputs = model(**image_inputs, output_hidden_states=True, return_dict=True)
        last_hidden = outputs.hidden_states[-1]
        
        # Mean pooling
        mask = image_inputs['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).to(last_hidden.dtype)
        img_emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                
        # 提取文本 embedding
        text_inputs = {k: v.to(device) for k, v in batch['text_inputs'].items()
                      if isinstance(v, torch.Tensor)}
                
        outputs = model(**text_inputs, output_hidden_states=True, return_dict=True)
        last_hidden = outputs.hidden_states[-1]
                
        mask = text_inputs['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).to(last_hidden.dtype)
        txt_emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                
        return img_emb, txt_emb
                
    def compute_recall_at_k_batch(self, similarity_matrix, k):

        B = similarity_matrix.shape[0]
        
        _, topk_indices = similarity_matrix.topk(k, dim=1)  # [B, k]
        
        correct = torch.arange(B, device=similarity_matrix.device).unsqueeze(1)  # [B, 1]
        
        correct_count = (topk_indices == correct).any(dim=1).sum().item()
        
        return correct_count
    
    def evaluate(self, model, dataloader, device='cuda'):
        """
        逐 batch 评估 Recall@K
        Returns:
            metrics: dict, 包含所有维度的所有指标
        """
        logger.info("开始评估 Recall@K (逐 batch 计算)")

        model.eval()
        
        # 初始化统计字典: {dim: {k: {i2t_correct: count, t2i_correct: count}}}
        stats = {}
        for dim in self.nesting_dims:
            stats[dim] = {}
            for k in self.k_values:
                stats[dim][k] = {
                    'i2t_correct': 0,  # Image → Text 正确数
                    't2i_correct': 0   # Text → Image 正确数
                }
        
        total_samples = 0  # 总样本数
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="评估 Recall", leave=False):
                img_emb, txt_emb = self.extract_batch_embeddings(
                    model, batch, device
                )
        
                batch_size = img_emb.shape[0]
                total_samples += batch_size
            
                # 对每个 MRL 维度评估
                for dim in self.nesting_dims:
                    # 切片到当前维度
                    img_emb_d = img_emb[:, :dim]  # [B, dim]
                    txt_emb_d = txt_emb[:, :dim]   # [B, dim]
            
                    # 归一化
                    img_emb_d = F.normalize(img_emb_d, p=2, dim=1)
                    txt_emb_d = F.normalize(txt_emb_d, p=2, dim=1)
            
                    # 计算相似度矩阵 [B, B]
                    similarity = torch.matmul(img_emb_d, txt_emb_d.T)

                    # 计算每个 k 值的 Recall
                    for k in self.k_values:
                        if k <= batch_size: 
                            # Image → Text
                            i2t_correct = self.compute_recall_at_k_batch(similarity, k)
                            stats[dim][k]['i2t_correct'] += i2t_correct

                            # Text → Image
                            t2i_correct = self.compute_recall_at_k_batch(similarity.T, k)
                            stats[dim][k]['t2i_correct'] += t2i_correct

        logger.info(f"✓ 评估完成，总样本数: {total_samples}")

        # 计算最终指标
        all_metrics = {}

        for dim in self.nesting_dims:
            i2t_recalls = {}
            t2i_recalls = {}

            for k in self.k_values:
                # 计算 Recall@K = 正确数 / 总样本数
                i2t_recall = stats[dim][k]['i2t_correct'] / total_samples
                t2i_recall = stats[dim][k]['t2i_correct'] / total_samples
            
                i2t_recalls[f'R@{k}'] = {
                    'recall': i2t_recall,
                    'correct': stats[dim][k]['i2t_correct'],
                    'total': total_samples
                }
                t2i_recalls[f'R@{k}'] = {
                    'recall': t2i_recall,
                    'correct': stats[dim][k]['t2i_correct'],
                    'total': total_samples
                }

            # 计算 Mean Recall (对所有 k 值的 recall 求平均)
            i2t_mean_recall = sum(v['recall'] for v in i2t_recalls.values()) / len(self.k_values)
            t2i_mean_recall = sum(v['recall'] for v in t2i_recalls.values()) / len(self.k_values)
            
            # 计算双向平均 Recall
            bidirectional_recalls = {}
            for k in self.k_values:
                i2t_r = i2t_recalls[f'R@{k}']['recall']
                t2i_r = t2i_recalls[f'R@{k}']['recall']
                bidirectional_recalls[f'R@{k}'] = (i2t_r + t2i_r) / 2

            # 保存结果
            all_metrics[f'dim_{dim}'] = {
                'i2t': i2t_recalls,
                't2i': t2i_recalls,
                'i2t_mean_recall': i2t_mean_recall,  # Image → Text Mean Recall
                't2i_mean_recall': t2i_mean_recall,  # Text → Image Mean Recall
                'bidirectional': bidirectional_recalls,
                'overall_mean': (i2t_mean_recall + t2i_mean_recall) / 2  # 双向 Mean Recall
            }
        
        # 计算所有维度的总平均
        overall_mean = sum(m['overall_mean'] for m in all_metrics.values()) / len(self.nesting_dims)
        all_metrics['overall_mean'] = overall_mean
        
        return all_metrics
    
    def evaluate_with_stats(self, model, dataloader, device='cuda'):
        """
        评估 Recall@K，返回原始统计数据（用于分布式评估）
        Returns:
            stats: dict, 包含所有维度的统计数据，可用于跨 rank 累加后计算平均 recall
        """
        model.eval()

        # 初始化统计字典: {dim: {k: {'i2t_correct': count, 't2i_correct': count, 'total': count}}}
        stats = {}
        for dim in self.nesting_dims:
            stats[dim] = {}
            for k in self.k_values:
                stats[dim][k] = {
                    'i2t_correct': 0,
                    't2i_correct': 0,
                    'total': 0
                }

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="评估 Recall", leave=False):
                img_emb, txt_emb = self.extract_batch_embeddings(
                    model, batch, device
                )

                batch_size = img_emb.shape[0]

                # 对每个 MRL 维度评估
                for dim in self.nesting_dims:
                    img_emb_d = img_emb[:, :dim]
                    txt_emb_d = txt_emb[:, :dim]

                    # 归一化
                    img_emb_d = F.normalize(img_emb_d, p=2, dim=1)
                    txt_emb_d = F.normalize(txt_emb_d, p=2, dim=1)

                    # 计算相似度矩阵
                    similarity = torch.matmul(img_emb_d, txt_emb_d.T)

                    # 计算每个 k 值的 Recall
                    for k in self.k_values:
                        if k <= batch_size:
                            i2t_correct = self.compute_recall_at_k_batch(similarity, k)
                            t2i_correct = self.compute_recall_at_k_batch(similarity.T, k)
                            stats[dim][k]['i2t_correct'] += i2t_correct
                            stats[dim][k]['t2i_correct'] += t2i_correct
                            stats[dim][k]['total'] += batch_size

        return stats

    @staticmethod
    def aggregate_stats(all_stats):
        """
        累加所有 rank 的统计数据，并计算最终的 recall
        Args:
            all_stats: list of stats dicts from all ranks
        Returns:
            metrics: dict, 与 evaluate() 返回格式相同的指标字典
        """
        if not all_stats:
            return {}

        # 获取维度信息
        first_stats = all_stats[0]
        nesting_dims = list(first_stats.keys())
        k_values = list(first_stats[nesting_dims[0]].keys())

        # 累加所有 rank 的统计数据
        aggregated_stats = {}
        for dim in nesting_dims:
            aggregated_stats[dim] = {}
            for k in k_values:
                i2t_correct = sum(stats[dim][k]['i2t_correct'] for stats in all_stats)
                t2i_correct = sum(stats[dim][k]['t2i_correct'] for stats in all_stats)
                total = sum(stats[dim][k]['total'] for stats in all_stats)
                aggregated_stats[dim][k] = {
                    'i2t_correct': i2t_correct,
                    't2i_correct': t2i_correct,
                    'total': total
                }

        # 计算 recall
        all_metrics = {}
        for dim in nesting_dims:
            i2t_recalls = {}
            t2i_recalls = {}

            for k in k_values:
                s = aggregated_stats[dim][k]
                i2t_recall = s['i2t_correct'] / s['total'] if s['total'] > 0 else 0
                t2i_recall = s['t2i_correct'] / s['total'] if s['total'] > 0 else 0

                i2t_recalls[f'R@{k}'] = {
                    'recall': i2t_recall,
                    'correct': s['i2t_correct'],
                    'total': s['total']
                }
                t2i_recalls[f'R@{k}'] = {
                    'recall': t2i_recall,
                    'correct': s['t2i_correct'],
                    'total': s['total']
                }

            i2t_mean_recall = sum(v['recall'] for v in i2t_recalls.values()) / len(k_values)
            t2i_mean_recall = sum(v['recall'] for v in t2i_recalls.values()) / len(k_values)

            # 双向平均
            bidirectional_recalls = {}
            for k in k_values:
                i2t_r = i2t_recalls[f'R@{k}']['recall']
                t2i_r = t2i_recalls[f'R@{k}']['recall']
                bidirectional_recalls[f'R@{k}'] = (i2t_r + t2i_r) / 2

            all_metrics[f'dim_{dim}'] = {
                'i2t': i2t_recalls,
                't2i': t2i_recalls,
                'i2t_mean_recall': i2t_mean_recall,
                't2i_mean_recall': t2i_mean_recall,
                'bidirectional': bidirectional_recalls,
                'overall_mean': (i2t_mean_recall + t2i_mean_recall) / 2
            }

        # 计算所有维度的总平均
        overall_mean = sum(m['overall_mean'] for m in all_metrics.values()) / len(nesting_dims)
        all_metrics['overall_mean'] = overall_mean

        return all_metrics

    def log_metrics(self, metrics, step=None, epoch=None):
        """
        输出评估指标
        """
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
            logger.info(f"\n【维度 {dim}】")
            
            # Image → Text
            logger.info("  Image → Text:")
            for k, v in dim_metrics['i2t'].items():
                logger.info(f"    {k}: {v['recall']:.4f} ({v['correct']}/{v['total']})")
            logger.info(f"    Mean Recall: {dim_metrics['i2t_mean_recall']:.4f}")
            
            # Text → Image
            logger.info("  Text → Image:")
            for k, v in dim_metrics['t2i'].items():
                logger.info(f"    {k}: {v['recall']:.4f} ({v['correct']}/{v['total']})")
            logger.info(f"    Mean Recall: {dim_metrics['t2i_mean_recall']:.4f}")

            # 双向平均
            logger.info("  双向平均:")
            for k, v in dim_metrics['bidirectional'].items():
                logger.info(f"    {k}: {v:.4f}")
            logger.info(f"    Overall Mean: {dim_metrics['overall_mean']:.4f}")

        logger.info(f"\n【所有维度平均 Mean Recall】: {metrics['overall_mean']:.4f}")
        logger.info("="*80)