import torch
import torch.nn as nn
import torch.nn.functional as F


class MRLHead(nn.Module):

    def __init__(self, input_dim, nesting_dims:list, temperature=0.05):
        super().__init__()

        self.nesting_dims = sorted(nesting_dims)  # 确保维度是递增的
        self.temperature = temperature

        self.max_dim = max(nesting_dims)
        self.projection = nn.Linear(input_dim, self.max_dim, bias=False)
        # 使用正交初始化来保持不同维度的独立性
        nn.init.orthogonal_(self.projection.weight)
    
        self.to(torch.bfloat16)
    

    def forward(self, hidden_states, labels=None):
        # 如果是 3D tensor，进行池化（取序列的平均或最后一个token）
        if hidden_states.dim() == 3:
            # 这里使用平均池化，你也可以选择取最后一个 token
            hidden_states = hidden_states.mean(dim=1)  
            # 取最后一个token
            #hidden_states = hidden_states[:-1:]

        # 投影到最大维度
        embeddings = self.projection(hidden_states)  # [Batch, Max_Dim]

        # print(f"[MRLHead] After projection dtype: {embeddings.dtype}")
        # print(f"[MRLHead] Projection weight dtype: {self.projection.weight.dtype}")

        batch_size = embeddings.shape[0]

        #  in-batch negatives
        if labels is None:
            labels = torch.arange(batch_size, device=embeddings.device)

        total_loss = 0.0
        loss_dict = {}

        # 对每个嵌套维度计算对比学习损失
        for dim in self.nesting_dims:
            # 切片到当前维度
            emb_slice = embeddings[:, :dim]  # [Batch, Dim]

            # print(f"[MRLHead] emb_slice dtype before normalize: {emb_slice.dtype}")

            # L2 归一化
            emb_slice = F.normalize(emb_slice, p=2, dim=1)

            # print(f"[MRLHead] emb_slice dtype after normalize: {emb_slice.dtype}")

            # 计算相似度矩阵
            logits = torch.matmul(emb_slice, emb_slice.T) / self.temperature  # [Batch, Batch]

            # print(f"[MRLHead] logits dtype after matmul: {logits.dtype}")

            # 对比学习损失（双向）
            loss_i2j = F.cross_entropy(logits, labels)
            loss_j2i = F.cross_entropy(logits.T, labels)
            current_dim_loss = (loss_i2j + loss_j2i) / 2.0

            total_loss += current_dim_loss
            loss_dict[f'mrl_loss_dim_{dim}'] = current_dim_loss.item()

        # 平均所有维度的损失
        total_loss = total_loss / len(self.nesting_dims)

        return total_loss, embeddings, loss_dict


class MRLWrapper(nn.Module):

    def __init__(self, base_model, mrl_head, pooling_strategy='mean'):
        super().__init__()
        self.base_model = base_model
        self.mrl_head = mrl_head
        self.pooling_strategy = pooling_strategy


    def get_hidden_states(self, **inputs):
        """
        从 Qwen3-VL 模型提取隐藏状态
        """
        # 获取模型输出，包含隐藏状态
        outputs = self.base_model(
            **inputs,
            output_hidden_states=True,
            return_dict=True
        )

        # 取最后一层的隐藏状态
        last_hidden_state = outputs.hidden_states[-1]  # [Batch, Seq_Len, Hidden_Dim]

        # 应用池化策略
        if self.pooling_strategy == 'mean':
            # 平均池化（考虑 attention_mask）
            attention_mask = inputs.get('attention_mask', None)
            if attention_mask is not None:
       
                mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size())
                mask_expanded = mask_expanded.to(torch.bfloat16)
                sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled = sum_embeddings / sum_mask
            else:
                pooled = last_hidden_state.mean(dim=1)
        elif self.pooling_strategy == 'last':
            # 取最后一个有效 token
            attention_mask = inputs.get('attention_mask', None)
            if attention_mask is not None:
                seq_lengths = attention_mask.sum(dim=1) - 1
                batch_size = last_hidden_state.shape[0]
                pooled = last_hidden_state[torch.arange(batch_size), seq_lengths]
            else:
                pooled = last_hidden_state[:, -1, :]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        return pooled

    def forward(self, **inputs):
        """
        Args:
            inputs: 包含 input_ids, attention_mask, pixel_values, labels 等

        """
        # print(f" base_model dtype: {next(self.base_model.parameters()).dtype}")
        # print(f" mrl_head dtype: {next(self.mrl_head.parameters()).dtype}")

        # 提取标签（如果有）
        # labels = inputs.pop('labels', None)
        labels = None

        # 1. 计算语言模型损失（如果提供了标签）
        lm_loss = None
        
        if labels is not None:
            outputs = self.base_model(**inputs, labels=labels, return_dict=True)
            lm_loss = outputs.loss

        # 2. 提取隐藏状态用于 MRL
        hidden_states = self.get_hidden_states(**inputs)

        # 3. 计算 MRL 损失
        mrl_loss, embeddings, mrl_loss_dict = self.mrl_head(hidden_states)

        # 4. 组合损失
        loss_dict = {'mrl_loss': mrl_loss.item()}
        loss_dict.update(mrl_loss_dict)

        if lm_loss is not None:
            total_loss = lm_loss + mrl_loss
            loss_dict['lm_loss'] = lm_loss.item()
        else:
            total_loss = mrl_loss
            loss_dict['lm_loss'] = 0.0

        loss_dict['total_loss'] = total_loss.item()

        return {
            'loss': total_loss,
            'lm_loss': lm_loss,
            'mrl_loss': mrl_loss,
            'embeddings': embeddings,
            'loss_dict': loss_dict
        }
