import torch
import math
import torch.nn as nn

def reposition(x, primal_indices):
	""" Reposition a tensor x according to primal_indices
	Arguments:
		- x: a tensor [bsz, num_heads, seq_len, head_dim] or [seq_len, dim]
		- primal_indices: a indice vector
	"""
	assert len(x.shape) in [2, 4], "x should be a 2D or 4D tensor"
	primal_indices = primal_indices.to(x.device)
	if len(x.shape) == 4:
		bsz, num_heads, seq_len, head_dim = x.shape
		if len(primal_indices.shape) > 1:
			remain_num = seq_len - primal_indices.shape[-1]
			primal_indices = primal_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
			primal_x = torch.gather(x, dim=2, index=primal_indices)
			mask = torch.ones((bsz, num_heads,seq_len, head_dim), dtype=torch.bool).to(x.device)
			mask.scatter_(dim=2, index=primal_indices, value=False)
			remain_x = x[mask].reshape(bsz, num_heads, remain_num, head_dim)
		else:
			primal_x = x[:, :, primal_indices, :]
			remain_num = seq_len - len(primal_indices)
			mask = torch.ones((bsz, num_heads,seq_len, head_dim), dtype=torch.bool).to(x.device)
			mask[:, :, primal_indices, :] = False
			remain_x = x[mask].reshape(bsz, num_heads, remain_num, head_dim)
		return torch.cat((primal_x, remain_x), dim=2).contiguous()
	else:
		seq_len, dim = x.shape
		remain_num = seq_len - len(primal_indices)
		primal_x = x[primal_indices, :]
		mask = torch.ones((seq_len, dim), dtype=torch.bool).to(x.device)
		mask[primal_indices] = False
		remain_x = x[mask].reshape(remain_num, dim)
		return torch.cat((primal_x, remain_x), dim=0).contiguous()

# def generate_mask(seq_len, primal_indices, pool_size, device, dtype):
# 	""" Generate a mask for pooling
# 	Arguments:
# 		- seq_len: the length of sequence
# 		- primal_indices: a indice vector
# 		- pool_size: the size of pooling
# 	Returns:
# 		- mask: a mask tensor [seq_len, len(primal_indices)+num_pool]
# 	"""
# 	num_primal_tokens = len(primal_indices)
# 	num_pooling_tokens = seq_len - num_primal_tokens
# 	assert num_pooling_tokens % pool_size == 0, "pool_size should be a divisor of num_pooling_tokens"
# 	num_pool = num_pooling_tokens // pool_size
# 	row_ind = torch.arange(seq_len)[:, None]
# 	row_ind = reposition(row_ind, primal_indices)
# 	col_ind = row_ind.clone().transpose(0,1)
# 	primal_col = col_ind[:, :num_primal_tokens]
# 	pool_col = col_ind[:, num_primal_tokens:]
# 	pool_col = pool_col[:,pool_size-1::pool_size]

# 	primal_mask = row_ind >= primal_col
# 	pool_mask = row_ind >= pool_col
# 	mask = torch.concat((primal_mask, pool_mask), dim=1)
# 	# col_ind = torch.cat((primal_col, pool_col), dim=1)
# 	# row_ind
# 	print(mask, col_ind, row_ind)

def reposition_with_causal_constraint(tensor, indices):
    # 确保重新排序后仍然保持因果关系
    # 可以通过记录原始位置并在attention mask中体现
    original_positions = torch.arange(tensor.size(2), device=tensor.device)
    position_map = torch.zeros_like(original_positions)
    position_map[indices] = original_positions[:len(indices)]
    return tensor, position_map

def generate_mask(seq_len, primal_indices, pool_size, num_pool, device, dtype):
	""" Generate a mask for pooling
	Arguments:
	  - seq_len: the length of sequence
	  - primal_indices: a indice vector
	  - pool_size: the size of pooling
	Returns:
	  - mask: a mask tensor [seq_len, len(primal_indices)+num_pool]
	"""
	num_primal_tokens = len(primal_indices)
	num_pooling_tokens = num_pool * pool_size
	remain_num = seq_len - num_pooling_tokens - num_primal_tokens
	assert num_pooling_tokens % pool_size == 0, "pool_size should be a divisor of num_pooling_tokens"
	row_ind = torch.arange(seq_len)[:, None]

	col_ind = reposition(row_ind, primal_indices)
	col_ind = col_ind.transpose(0,1)
	primal_col = col_ind[:, :num_primal_tokens]
	not_important_col = col_ind[:, num_primal_tokens:]
	comp_mask_pre = row_ind >= not_important_col

	pool_col = not_important_col[:,:num_pooling_tokens]
	pool_col = pool_col[:,pool_size-1::pool_size]#group

	primal_mask = row_ind >= primal_col#generate bool mask
	pool_mask = row_ind >= pool_col

	remain_mask = torch.zeros((seq_len, remain_num), dtype=torch.bool)
	ao_mask = torch.concat([pool_mask.repeat_interleave(pool_size, dim=1), remain_mask], dim=1)
	comp_mask = comp_mask_pre ^ ao_mask#expand and generate mask


	mask = torch.concat((primal_mask, pool_mask, comp_mask), dim=1)	
	# ---------------- for rebuttal: without not_important_kv -----------------------
	# mask = torch.concat((primal_mask, pool_mask), dim=1)

	mask = mask.to(device=device, dtype=torch.bool)
	return mask

def get_primal_indices(Q, K, num_primal, primal_func='topk'):
	"""
	"""
	bsz, num_heads, q_len, head_dim = Q.shape
	probe_ids = torch.cat([torch.arange(int(q_len-0.05*q_len), q_len), \
                torch.randint(0, max(int(q_len-0.05*q_len), 10), (int(0.05*q_len), ))]) ## use rand + recent tokens
            
	probe_query_states = Q[:,:,probe_ids,:]
	attn_weights = torch.matmul(probe_query_states, K.transpose(2, 3)) / math.sqrt(head_dim)

	attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(Q.dtype)
	token_attn_sum = attn_weights.sum(2) # sum on seq_len dimension
	token_attn_sum = token_attn_sum.sum(1) # sum on num_heads dimension
	token_attn_sum = token_attn_sum / torch.flip(torch.arange(1,token_attn_sum.shape[-1]+1, device=token_attn_sum.device), dims=(0,)).unsqueeze(0)
	if primal_func == 'topk':
		primal_indices = token_attn_sum.topk(num_primal, dim=-1)[1]
	elif primal_func == 'bottomk':
		primal_indices = token_attn_sum.topk(num_primal, dim=-1, largest=False)[1]
	elif primal_func == 'random':
		primal_indices = torch.randperm(token_attn_sum.shape[-1])[:num_primal]
	else:
		raise ValueError(f'primal_func must be one of topk, bottomk, random, but get {primal_func}')
	primal_indices, _ = torch.sort(primal_indices, dim=-1) # sort the indices
	# print(token_attn_sum)
	return primal_indices

def get_primal_indices_last(Q, K, num_primal, attention_mask=None):
	"""
	"""
	bsz, num_heads, q_len, head_dim = Q.shape
	Q = Q[:,:,-1:,:]
	attn_weights = torch.matmul(Q, K.transpose(2, 3)) / math.sqrt(head_dim)
	attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(Q.dtype)
	attn_weights = attn_weights.squeeze(-2)
	attn_weights = attn_weights.sum(1) # sum on num_heads dimension
	primal_indices = attn_weights.topk(num_primal, dim=-1)[1]
	primal_indices, _ = torch.sort(primal_indices, dim=-1) # sort the indices
	# print(token_attn_sum)
	return primal_indices

if __name__ == '__main__':
	# test reposition function
	def test_reposition(seq_len, num_heads, head_dim, primal_indices=[1,3]):
		x = torch.arange(seq_len).reshape(1,1,seq_len,1).repeat(1,num_heads,1,head_dim)
		print(x)
		print(reposition(x, torch.tensor(primal_indices)))

	def test_primal_indices(Q, K, primal_ratio, attention_mask=None):
		primal_indices = get_primal_indices(Q, K, primal_ratio, attention_mask)
		print(primal_indices)

	def test_primal_indices_last(Q,K,primal_ratio, attention_mask=None):
		primal_indices = get_primal_indices_last(Q,K,primal_ratio)
		print(primal_indices)

	def test_mask(seq_len, primal_indices, pool_size):
		num_pool = (seq_len-len(primal_indices)) // pool_size
		mask = generate_mask(seq_len, primal_indices, pool_size, num_pool,'cpu', torch.bool)
		return mask
	
	def upper_triangular_zero_diag(seq_len):
		# Create a tensor with 1s above the diagonal (k=1)
		upper_triangular = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
		return upper_triangular
	
	# Function to generate a lower triangular matrix
	def lower_triangular_matrix(n):
		# Create a tensor with 1s below and on the diagonal (k=0)
		lower_triangular = torch.tril(torch.ones(n, n), diagonal=0)
		return lower_triangular
              
	
	# seq_lens = torch.randint(20, 200, (100,))
	# # test(6, 3, 5, [2,4])
	# """for seq_len in seq_lens:
	# 	mask, ori_mask=generate_mask(seq_len, torch.arange(0, seq_len), 2, torch.device('cpu'), torch.float32)
	# 	reverse_mask = lower_triangular_matrix(seq_len).to(dtype=int)
	# 	print(sum(sum(ori_mask ^ reverse_mask)))"""
	q = torch.rand(1,3,6,2)
	k = torch.rand(1,3,6,2)
	test_primal_indices_last(q, k, 3)
	test_primal_indices(q, k, 3)

	# test_reposition(6,3,2, [1,3])
	# print(test_mask(8,torch.tensor([1,3,5]), 2))
	