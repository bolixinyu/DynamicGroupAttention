import torch
import math


def fast_calculate_fusion_weights(q: torch.Tensor, k:torch.Tensor, num_groups: int, num_heads: int):
    b, s, num_heads, head_size = k.shape
    assert s % num_groups == 0, f"sequence length {s} must be divisible by num_groups{num_groups}, {q.shape}, {k.shape}"

    group_size = s // num_groups

    q = q.view(b, num_groups, group_size, num_heads, head_size)
    k = k.view(b, num_groups, group_size, num_heads, head_size)
    q = q.transpose(2,3) # b, num_groups, num_heads, group_size, head_size
    k = k.transpose(2,3) # b, num_groups, num_heads, group_size, head_size
 
    group_vector = q[:,:,:,-1:,:] # b, num_groups, num_heads, 1, head_size

    weight = k * group_vector # b, num_groups, num_heads, group_size, head_size
    weight = weight.sum(dim=-1, keepdim=False) # b, num_groups, num_heads, group_size

    weight = weight / math.sqrt(head_size)
    weight = weight.softmax(dim=-1) # b, num_groups, num_heads, group_size

    return weight # b, num_groups, num_heads, group_size

def fast_calculate_fusion_weights_v2(q: torch.Tensor, k:torch.Tensor, num_groups: int, num_heads: int):
    b, s, num_heads,  head_size = k.shape
    assert s % num_groups == 0, f"sequence length {s} must be divisible by num_groups{num_groups}, {q.shape}, {k.shape}"

    group_size = s // num_groups

    k = k.view(b, num_groups, group_size, num_heads, head_size)
    k = k.transpose(2,3) # b, num_groups, num_heads, group_size, head_size
 
    group_vector = q # b, num_groups, num_heads, 1, head_size

    weight = k * group_vector # b, num_groups, num_heads, group_size, head_size
    weight = weight.sum(dim=-1, keepdim=False) # b, num_groups, num_heads, group_size

    weight = weight / math.sqrt(head_size)
    weight = weight.softmax(dim=-1) # b, num_groups, num_heads, group_size

    return weight # b, num_groups, num_heads, group_size

# def fast_calculate_fusion_weights_v2(q: torch.Tensor, k:torch.Tensor, num_groups: int, num_heads: int):
#     b, num_heads, s, head_size = k.shape
#     assert s % num_groups == 0
#     # assert d % num_heads == 0

#     group_size = s // num_groups
#     # head_size = d // num_heads

#     k = k.view(b, num_heads, num_groups, group_size, head_size)
#     # q = q.transpose(2,3) # b, num_groups, num_heads, group_size, head_size
#     k = k.transpose(1,2) # b, num_groups, num_heads, group_size, head_size
 
#     group_vector = q # b, num_groups, num_heads, 1, head_size

#     # weight = k * group_vector # b, num_groups, num_heads, group_size, head_size
#     # weight = weight.sum(dim=-1, keepdim=False) # b, num_groups, num_heads, group_size
    
#     weight = group_vector @ k.transpose(-1,-2) # b,num_groups, num_heads, 1, group_size
#     weight = weight.squeeze(-2)

#     weight = weight / math.sqrt(head_size)
#     weight = weight.softmax(dim=-1) # b, num_groups, num_heads, group_size

#     return weight # b, num_groups, num_heads, group_size

# x = torch.rand(4,16,32)
# fast_calculate_fusion_weights(x,x,4,2)