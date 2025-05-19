import torch


def weights_from_last_token(attn_map: torch.Tensor, scale: float):
    '''
    inputs: attn_map should have shape (bsz*g, h, n, m), g denotes the number of groups,
            n and m can be same or not
            scale is a float to scale the attention map
    outputs: weights for token fusion, shape should be (bsz*g, h, m), 
             it only pick the attn weight from the last token
    '''
    _map = attn_map[:, :, -1, :] / scale
    return torch.softmax(
        _map,
        dim=-1,
    )


def weights_from_all_token(attn_map: torch.Tensor):
    '''
    inputs: attn_map should have shape (bsz*g, h, n, m), g denotes the number of groups,
            n and m should be the same
    outputs: weights for token fusion, shape should be (bsz*g, h, m), 
             it consider all the tokens to generate the weight
    '''
    bszg, h, n, m = attn_map.shape
    if n != m:
        raise ValueError("Attention map should be a square matrix.")

    attn_map = attn_map.masked_fill(attn_map.isneginf(), 0)

    attn_map_sum_over_tokens = attn_map.sum(dim=-2, keepdim=False)


    num_attn_each_token = torch.arange(start=n, end=0, step=-1,
                                       device=attn_map.device, dtype=attn_map.dtype)
    return torch.softmax(
        attn_map_sum_over_tokens / num_attn_each_token,
        dim=-1
    )

def _weight_pooling(weight, inter_key_states, inter_value_states, pool_size, num_heads):
    # [bsz, q_len, d] -> [bsz, num_pool, pool_size, num_heads, head_dim] -> [bsz, num_heads, num_pool, pool_size, head_dim]
    bsz, q_len, dim = inter_key_states.shape
    num_pool = q_len // pool_size
    inter_key_states = inter_key_states.reshape(bsz, num_pool, pool_size, num_heads, -1)
    inter_value_states = inter_value_states.reshape(bsz, num_pool, pool_size, num_heads, -1)
    inter_key_states = inter_key_states.permute(0, 3, 1, 2, 4)
    inter_value_states = inter_value_states.permute(0, 3, 1, 2, 4)

    key_pooled = (inter_key_states*weight).sum(dim=-2)
    value_pooled = (inter_value_states*weight).sum(dim=-2)
    key_pooled = key_pooled.permute(0, 2, 1, 3).reshape(bsz, num_pool, dim)
    value_pooled = value_pooled.permute(0, 2, 1, 3).reshape(bsz, num_pool, dim)
    return key_pooled, value_pooled

def _weighted_pooling_group_vector(weight_func, inter_key_states, inter_value_states, pool_size,
                                   raw_attn_map, scale):
    # output: [bsz, num_pool, d]
    bsz, q_len, dim = inter_key_states.shape
    num_pool = q_len // pool_size
    num_heads= raw_attn_map.shape[1]

    assert raw_attn_map.shape == (bsz*num_pool, num_heads, pool_size, pool_size)
    assert weight_func in ['all', 'last'], f"weight_func should be either 'all' or 'last' but get {weight_func}"
    if weight_func == "last":
        weight = weights_from_last_token(raw_attn_map, scale=scale)
    else:
        weight = weights_from_all_token(raw_attn_map)

    # weight [bsz*num_pool, h, pool_size] -> [bsz, h, num_pool, pool_size, 1]
    weight = weight.reshape(bsz, num_pool, num_heads, pool_size)
    weight = weight.permute(0, 2, 1, 3).unsqueeze(-1)

    key_pooled, value_pooled = _weight_pooling(weight, inter_key_states, inter_value_states, pool_size, num_heads)

    return key_pooled, value_pooled


if  __name__ == '__main__':
    weight_func = 'all'
    bsz, q_len, heads, head_dim = 1, 64, 4, 4
    
    inter_key_states = torch.randn(bsz, q_len, heads*head_dim)
    inter_value_states = torch.randn(bsz, q_len, heads*head_dim)
    pool_size = 16
    num_pool = q_len // pool_size
    raw_attn_map = torch.randn(bsz*num_pool, heads, pool_size, pool_size)
    attn_bias = torch.zeros(pool_size, pool_size, dtype=inter_key_states.dtype)
    temp_mask = torch.ones(pool_size, pool_size, dtype=torch.bool).tril(diagonal=0)
    attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
    attn_bias.to(raw_attn_map.dtype)
    raw_attn_map = raw_attn_map + attn_bias
    
    key_pooled, value_pooled = _weighted_pooling_group_vector(weight_func, inter_key_states, inter_value_states, pool_size, raw_attn_map)
    
    