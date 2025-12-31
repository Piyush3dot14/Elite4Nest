import torch
import torch.nn.functional as F

def attention_pooling(hidden_states):
    weights = F.softmax(hidden_states.mean(dim=-1), dim=1)
    return torch.sum(hidden_states * weights.unsqueeze(-1), dim=1)
