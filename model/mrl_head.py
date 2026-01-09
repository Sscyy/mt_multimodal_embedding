import torch
import torch.nn as nn

# 一个固定维度作用
class MRLHead(nn.Module):
    
    def __init__(self, input_dim, output_dim):

        super().__init__()

        self.projection = nn.Linear(input_dim, output_dim, bias=False)
        
        nn.init.orthogonal_(self.projection.weight)
        
        self.to(torch.bfloat16)
    
    def forward(self, hidden_states):

        return self.projection(hidden_states)