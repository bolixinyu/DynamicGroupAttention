import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

from .calculate_weights import fast_calculate_fusion_weights, fast_calculate_fusion_weights_v2
from .weight_genneration import _weight_pooling
from .utils import reposition, generate_mask, get_primal_indices, get_primal_indices_last

import transformers
from transformers.cache_utils import Cache
from transformers.utils import logging
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

logger = logging.get_logger(__name__)

def dynamic_grouping_attn_forward(
		self,
		hidden_states: torch.Tensor,
		attention_mask: Optional[torch.Tensor] = None,
		position_ids: Optional[torch.LongTensor] = None,
		past_key_value: Optional[Cache] = None,
		output_attentions: bool = False,
		use_cache: bool = False,
		cache_position: Optional[torch.LongTensor] = None,
		position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.45
		**kwargs,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
		bsz, q_len, _ = hidden_states.size()
		logger.warning_once(
			"------------------this is in customized attention forwar--------------"
		)
		if self.config.pretraining_tp > 1:
			key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
			query_slices = self.q_proj.weight.split(
				(self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
			)
			key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
			value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

			query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
			query_states = torch.cat(query_states, dim=-1)

			key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
			key_states = torch.cat(key_states, dim=-1)

			value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
			value_states = torch.cat(value_states, dim=-1)

		else:
			query_states = self.q_proj(hidden_states)
			key_states = self.k_proj(hidden_states)
			value_states = self.v_proj(hidden_states)

		query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
		key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
		value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

		if position_embeddings is None:
			logger.warning_once(
				"The attention layers in this model are transitioning from computing the RoPE embeddings internally "
				"through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
				"`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.45 `position_ids` will be "
				"removed and `position_embeddings` will be mandatory."
			)
			cos, sin = self.rotary_emb(value_states, position_ids)
		else:
			cos, sin = position_embeddings
		pooling_attention = attn_fwd
		attn_output = pooling_attention(query_states, key_states, value_states,
								  pooling_size, primal_ratio, self.attention_dropout,
								  self.num_key_value_groups, self.layer_idx, self.rotary_emb,
								  cos, sin, past_key_value, output_attentions, use_cache, cache_position)

		attn_output = attn_output.transpose(1, 2).contiguous()
		attn_output = attn_output.view(bsz, q_len, -1)

		attn_output = self.o_proj(attn_output)

		return attn_output, None, past_key_value

def dynamic_grouping_attn_forward_infer(
		self,
		hidden_states: torch.Tensor,
		attention_mask: Optional[torch.Tensor] = None,
		position_ids: Optional[torch.LongTensor] = None,
		past_key_value: Optional[Cache] = None,
		output_attentions: bool = False,
		use_cache: bool = False,
		cache_position: Optional[torch.LongTensor] = None,
		position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.45
		**kwargs,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
		bsz, q_len, _ = hidden_states.size()
		logger.warning_once(
			"------------------this is in customized attention forwar--------------"
		)
		if self.config.pretraining_tp > 1:
			key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
			query_slices = self.q_proj.weight.split(
				(self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
			)
			key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
			value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

			query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
			query_states = torch.cat(query_states, dim=-1)

			key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
			key_states = torch.cat(key_states, dim=-1)

			value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
			value_states = torch.cat(value_states, dim=-1)

		else:
			query_states = self.q_proj(hidden_states)
			key_states = self.k_proj(hidden_states)
			value_states = self.v_proj(hidden_states)

		query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
		key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
		value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

		if position_embeddings is None:
			logger.warning_once(
				"The attention layers in this model are transitioning from computing the RoPE embeddings internally "
				"through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
				"`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.45 `position_ids` will be "
				"removed and `position_embeddings` will be mandatory."
			)
			cos, sin = self.rotary_emb(value_states, position_ids)
		else:
			cos, sin = position_embeddings
		pooling_attention = attn_fwd_w_cache if use_cache and query_states.size(2)==1 else \
			attn_fwd_wo_cache
		attn_output = pooling_attention(query_states, key_states, value_states,
								  pooling_size, primal_ratio, self.attention_dropout,
								  self.num_key_value_groups, self.layer_idx, self.rotary_emb,
								  cos, sin, past_key_value, output_attentions, use_cache, cache_position)

		attn_output = attn_output.transpose(1, 2).contiguous()
		attn_output = attn_output.view(bsz, q_len, -1)

		attn_output = self.o_proj(attn_output)

		return attn_output, None, past_key_value

def _attention_impl(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, primal_indices: torch.Tensor,					
					attention_dropout: float, seq_len: int, pooling_size: int, num_pool: int):
	'''
	Q: [bsz, num_heads, num_pool + s_len, head_dim]
	K: [bsz, num_heads, num_pool + s_len, head_dim]
	V: [bsz, num_heads, num_pool + s_len, head_dim]
	'''
	attention_mask = None
	if Q.shape[2]>1:
		attention_mask = generate_mask(seq_len, primal_indices, pooling_size, num_pool, device=Q.device, dtype=Q.dtype)
	with torch.backends.cuda.sdp_kernel(enable_flash=True):
		output = F.scaled_dot_product_attention(Q, K, V,
										  attn_mask=attention_mask,
										  dropout_p=attention_dropout, is_causal=False)
	return output
	# masking


def attn_fwd(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
					  pooling_size: int, primal_ratio: float, attention_dropout: float,
					  num_key_value_groups: int, layer_idx: int, rope_embed,
					  cos: Optional[torch.Tensor] = None, sin: Optional[torch.Tensor] = None, 
					  past_key_value: Optional[Cache] = None,
					  output_attentions: bool = False,
					  use_cache: bool = False,
					  cache_position: Optional[torch.LongTensor] = None,
					  ):
	'''
	Q: [bsz, num_heads, s_len, head_dim]
	K: [bsz, num_heads, s_len, head_dim]
	V: [bsz, num_heads, s_len, head_dim]
	pooling_size: the size of the pooling window in pre-context
	window_size: the size of the window in slide window attention
	'''
	# pooling and concatenate
	# in inference stage, the seq len may not be multiple of 1024
	Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
	if use_cache and past_key_value is not None:
		# sin and cos are specific to RoPE models; cache_position needed for the static cache
		cache_kwargs = {"sin": sin, "cos": cos, 'pool_size': pooling_size}
		_, K, V = past_key_value.update_kv(Q,K, V, layer_idx, cache_kwargs)
	K = repeat_kv(K, num_key_value_groups)
	V = repeat_kv(V, num_key_value_groups)
	bsz, nh, k_len, hd = K.shape
	
	num_primal = max([int(k_len * primal_ratio), 1]) # the number of primal tokens at least, must lager than 1
	# num_primal = num_primal + ((k_len-num_primal)% pooling_size) # make sure the number of remaining tokens is multiple of pooling_size
	primal_indices = get_primal_indices(Q, K, num_primal=num_primal)
	primal_indices = primal_indices.squeeze(0).contiguous()
	repos_q, repos_k, repos_v = reposition(Q, primal_indices), reposition(K, primal_indices), reposition(V, primal_indices)
	pooling_len = ((k_len - num_primal) // pooling_size) * pooling_size # we only pooling the pre-context before fine-grained window attention
	num_pool = pooling_len // pooling_size # perform pooling attention when and only when the length of pre-context is larger than window size at least one group
	remain_num = (k_len-num_primal) % pooling_size
	if num_pool>0:
		primal_k, primal_v = repos_k[:, :, :num_primal], repos_v[:, :, :num_primal]
		not_important_q, not_important_k, not_important_v = repos_q[:, :, num_primal:], \
			repos_k[:, :, num_primal:], \
			repos_v[:, :, num_primal:]
		pooling_q, pooling_k, pooling_v = not_important_q[:,:,:pooling_len], \
			not_important_k[:,:,:pooling_len], not_important_v[:,:,:pooling_len]
		# import pdb; pdb.set_trace()
		weights = fast_calculate_fusion_weights(pooling_q.transpose(1,2),
												pooling_k.transpose(1,2),
												num_pool, nh)
		# [bsz, num_pool, num_heads, pooling_size] -> [bsz, num_heads, num_pool, pooling_size, 1]
		weights = weights.permute(0,2,1,3).unsqueeze(-1).contiguous()

		pooling_k, pooling_v = pooling_k.transpose(1,2).reshape(bsz, pooling_len, -1),\
			pooling_v.transpose(1,2).reshape(bsz, pooling_len, -1)

		# [bsz, num_pool, dim]
		pooled_k, pooled_v = _weight_pooling(weights, pooling_k, pooling_v, pooling_size, nh)

		# [bsz, num_pool, dim] -> [bsz, num_heads, num_pool, head_dim]
		pooled_k, pooled_v = pooled_k.reshape(bsz, num_pool, nh, -1).transpose(1,2).contiguous(),\
			pooled_v.reshape(bsz, num_pool, nh, -1).transpose(1,2).contiguous()
		
		if use_cache and past_key_value is not None:
			# sin and cos are specific to RoPE models; cache_position needed for the static cache
			cache_kwargs = {"sin": sin, "cos": cos, 'pool_size': pooling_size}
			pooled_k, pooled_v = past_key_value.update_group_kv(pooled_k, pooled_v, layer_idx, cache_kwargs)
			primal_k, primal_v = past_key_value.update_primal_kv(primal_k, primal_v, layer_idx, cache_kwargs)
		
		# concat the pooled and window k,v
		K = torch.cat([primal_k, pooled_k, not_important_k], dim=2)
		V = torch.cat([primal_v, pooled_v, not_important_v], dim=2)
		# ---------------- for rebuttal: without not_important_kv -----------------------
		# K = torch.cat([primal_k, pooled_k], dim=2)
		# V = torch.cat([primal_v, pooled_v], dim=2)
		# import pdb; pdb.set_trace()
	else:
		K = repos_k
		V = repos_v
	output = _attention_impl(Q, K, V, primal_indices,
						  attention_dropout, 
						  k_len, pooling_size,
						  num_pool)
	return output

def attn_fwd_wo_cache(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
					  pooling_size: int, primal_ratio: float, attention_dropout: float,
					  num_key_value_groups: int, layer_idx: int, rope_embed,
					  cos: Optional[torch.Tensor] = None, sin: Optional[torch.Tensor] = None, 
					  past_key_value: Optional[Cache] = None,
					  output_attentions: bool = False,
					  use_cache: bool = False,
					  cache_position: Optional[torch.LongTensor] = None,
					  ):
	'''
	Q: [bsz, num_heads, s_len, head_dim]
	K: [bsz, num_heads, s_len, head_dim]
	V: [bsz, num_heads, s_len, head_dim]
	pooling_size: the size of the pooling window in pre-context
	window_size: the size of the window in slide window attention
	'''
	# pooling and concatenate
	# in inference stage, the seq len may not be multiple of 1024
	Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
	if use_cache and past_key_value is not None:
		# sin and cos are specific to RoPE models; cache_position needed for the static cache
		cache_kwargs = {"sin": sin, "cos": cos, 'pool_size': pooling_size, 'seq_len': Q.shape[2]}
		_, K, V = past_key_value.update_kv(Q,K, V, layer_idx, cache_kwargs)
		K = K.to(Q.device)
		V = V.to(Q.device)
	K = repeat_kv(K, num_key_value_groups)
	V = repeat_kv(V, num_key_value_groups)
	bsz, nh, k_len, hd = K.shape
	
	num_primal = max([int(k_len * primal_ratio), 1]) # the number of primal tokens at least, must lager than 1
	pooling_len = ((k_len - num_primal) // pooling_size) * pooling_size # we only pooling the pre-context before fine-grained window attention
	num_pool = pooling_len // pooling_size # perform pooling attention when and only when the length of pre-context is larger than window size at least one group
	remain_num = (k_len-num_primal) % pooling_size
	full_len = num_primal+pooling_len
	full_Q, full_K, full_V = Q[:,:,:full_len], \
		K[:,:,:full_len], V[:,:,:full_len]
	primal_indices = get_primal_indices(full_Q, full_K, num_primal=num_primal)
	primal_indices = primal_indices.squeeze(0).contiguous()
	repos_q, repos_k, repos_v = reposition(Q, primal_indices), reposition(K, primal_indices), reposition(V, primal_indices)
	if num_pool>0:
		primal_k, primal_v = repos_k[:, :, :num_primal], repos_v[:, :, :num_primal]
		not_important_q, not_important_k, not_important_v = repos_q[:, :, num_primal:], \
			repos_k[:, :, num_primal:], \
			repos_v[:, :, num_primal:]
		pooling_q, pooling_k, pooling_v = not_important_q[:,:,:pooling_len], \
			not_important_k[:,:,:pooling_len], not_important_v[:,:,:pooling_len]
		# import pdb; pdb.set_trace()
		weights = fast_calculate_fusion_weights(pooling_q.transpose(1,2),
												pooling_k.transpose(1,2),
												num_pool, nh)
		# [bsz, num_pool, num_heads, pooling_size] -> [bsz, num_heads, num_pool, pooling_size, 1]
		weights = weights.permute(0,2,1,3).unsqueeze(-1).contiguous()

		pooling_k, pooling_v = pooling_k.transpose(1,2).reshape(bsz, pooling_len, -1),\
			pooling_v.transpose(1,2).reshape(bsz, pooling_len, -1)

		# [bsz, num_pool, dim]
		pooled_k, pooled_v = _weight_pooling(weights, pooling_k, pooling_v, pooling_size, nh)

		# [bsz, num_pool, dim] -> [bsz, num_heads, num_pool, head_dim]
		pooled_k, pooled_v = pooled_k.reshape(bsz, num_pool, nh, -1).transpose(1,2).contiguous(),\
			pooled_v.reshape(bsz, num_pool, nh, -1).transpose(1,2).contiguous()
		
		if use_cache and past_key_value is not None:
			# sin and cos are specific to RoPE models; cache_position needed for the static cache
			cache_kwargs = {"sin": sin, "cos": cos, 'pool_size': pooling_size, 'seq_len': Q.shape[2]}
			pooled_k, pooled_v = past_key_value.update_group_kv(pooled_k, pooled_v, layer_idx, cache_kwargs)
			primal_k, primal_v = past_key_value.update_primal_kv(primal_k, primal_v, layer_idx, cache_kwargs)
			pooled_k, pooled_v = pooled_k.to(device=Q.device), pooled_v.to(device=Q.device)
			primal_k, primal_v = primal_k.to(device=Q.device), primal_v.to(device=Q.device)
		
		# concat the pooled and window k,v
		K = torch.cat([primal_k, pooled_k, not_important_k], dim=2)
		V = torch.cat([primal_v, pooled_v, not_important_v], dim=2)

		# ---------------- for rebuttal: without not_important_kv -----------------------
		# K = torch.cat([primal_k, pooled_k], dim=2)
		# V = torch.cat([primal_v, pooled_v], dim=2)
		# logger.warning_once(
		# 	"---------------- for rebuttal: without not_important_kv -----------------------"
		# )
		
		# import pdb; pdb.set_trace()
	else:
		K = repos_k
		V = repos_v
	output = _attention_impl(Q, K, V, primal_indices,
						  attention_dropout, 
						  k_len, pooling_size,
						  num_pool)
	
	if not promp_len[layer_idx]:
		promp_len[layer_idx] = True
	return output

def attn_fwd_w_cache(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
							pooling_size: int, primal_ratio: float, attention_dropout: float,
							num_key_value_groups: int, layer_idx: int, rope_embed,
							cos: Optional[torch.Tensor] = None, sin: Optional[torch.Tensor] = None, 
							past_key_value: Optional[Cache] = None,
							output_attentions: bool = False,
							use_cache: bool = False,
							cache_position: Optional[torch.LongTensor] = None,
							):
	assert use_cache and past_key_value is not None, "This is only for kv cache, if not, use pooling_attention_wo_cache instead"
	Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
	num_primal = math.ceil(pooling_size * primal_ratio)
	cache_num = pooling_size + num_primal
	# sin and cos are specific to RoPE models; cache_position needed for the static cache
	cache_kwargs = {"sin": sin, "cos": cos, 'pool_size': cache_num}
	pooling_q, K, V = past_key_value.update_kv(Q,K, V, layer_idx, cache_kwargs)
	K = repeat_kv(K, num_key_value_groups)
	V = repeat_kv(V, num_key_value_groups)
	bsz, nh, k_len, hd = K.shape
	
	remain_num = past_key_value.get_remain_num(pooling_size, layer_idx)
	num_pool = remain_num // pooling_size
	if remain_num%cache_num==0 and num_pool>0:
		num_pool=1
		pooling_q = pooling_q[:, :, -cache_num:]
		pooling_k, pooling_v = K[:, :, -cache_num:], \
			V[:, :, -cache_num:]
		# Q: [bsz, num_heads, q_len, dim]-> [bsz, num_pool, num_heads, 1, dim]
		# pooling_q = Q[:,:,-1:].unsqueeze(1)
		primal_indices = get_primal_indices(pooling_q, pooling_k, num_primal=num_primal)
		primal_indices = primal_indices.squeeze(0).contiguous()
		repos_q, repos_k, repos_v = reposition(pooling_q, primal_indices), reposition(pooling_k, primal_indices), reposition(pooling_v, primal_indices)

		primal_k, primal_v = repos_k[:, :, :num_primal], repos_v[:, :, :num_primal]
		pooling_q, not_important_k, not_important_v = repos_q[:, :, num_primal:], \
			repos_k[:, :, num_primal:], \
			repos_v[:, :, num_primal:]
		# import pdb; pdb.set_trace()
		weights = fast_calculate_fusion_weights(pooling_q.transpose(1,2),
												not_important_k.transpose(1,2),
												num_pool, nh)
		# [bsz, num_pool, num_heads, pooling_size] -> [bsz, num_heads, num_pool, pooling_size, 1]
		weights = weights.permute(0,2,1,3).unsqueeze(-1).contiguous()

		pooling_k, pooling_v = not_important_k.transpose(1,2).reshape(bsz, pooling_size, -1),\
			not_important_v.transpose(1,2).reshape(bsz, pooling_size, -1)

		# [bsz, num_pool, dim]
		pooled_k, pooled_v = _weight_pooling(weights, pooling_k, pooling_v, pooling_size, nh)

		# [bsz, num_pool, dim] -> [bsz, num_heads, num_pool, head_dim]
		pooled_k, pooled_v = pooled_k.reshape(bsz, num_pool, nh, -1).transpose(1,2).contiguous(),\
			pooled_v.reshape(bsz, num_pool, nh, -1).transpose(1,2).contiguous()
		
		cache_kwargs = {"sin": sin, "cos": cos, 'pool_size': cache_num}
		pooled_k, pooled_v = past_key_value.update_group_kv(pooled_k, pooled_v, layer_idx, cache_kwargs)
		primal_k, primal_v = past_key_value.update_primal_kv(primal_k, primal_v, layer_idx, cache_kwargs)
		
		# concat the pooled and window k,v
		K = torch.cat([primal_k, pooled_k, not_important_k], dim=2)
		V = torch.cat([primal_v, pooled_v, not_important_v], dim=2)
		
		# ---------------- for rebuttal: without not_important_kv -----------------------
		# K = torch.cat([primal_k, pooled_k], dim=2)
		# V = torch.cat([primal_v, pooled_v], dim=2)

	elif past_key_value.group_key[layer_idx].shape[-2]>0:
		remain_num = past_key_value.get_remain_num(pooling_size, layer_idx)
		pooled_k, pooled_v = past_key_value.group_key[layer_idx].to(device=Q.device), \
			past_key_value.group_value[layer_idx].to(device=Q.device)
		primal_k, primal_v = past_key_value.primal_key[layer_idx].to(device=Q.device), \
			past_key_value.primal_value[layer_idx].to(device=Q.device)
		K = K[:,:, -remain_num:]
		V = V[:,:, -remain_num:]
		# concat the pooled and window k,v
		K = torch.cat([primal_k, pooled_k, K], dim=2)
		V = torch.cat([primal_v, pooled_v, V], dim=2)

		# ---------------- for rebuttal: without not_important_kv -----------------------
		# K = torch.cat([primal_k, pooled_k], dim=2)
		# V = torch.cat([primal_v, pooled_v], dim=2)
	
	output = _attention_impl(Q, K, V, None,
						  attention_dropout, 
						  k_len, pooling_size,
						  num_pool)
	return output

def replace_llama_attn_forward(infer=False, p_size = 16, primal_r=0., primal_f='topk'):
	global pooling_size
	global primal_ratio
	global promp_len
	global primal_func
	pooling_size = p_size
	primal_ratio = primal_r
	primal_func = primal_f
	assert primal_func in ['topk', 'bottomk', 'random'], f'primal_func should be one of topk, bottomk, random, but got {primal_func}'
	promp_len = [-1 for _ in range(32)]
	if infer:
		transformers.models.llama.modeling_llama.LlamaFlashAttention2.forward = dynamic_grouping_attn_forward_infer
		transformers.models.llama.modeling_llama.LlamaAttention.forward = dynamic_grouping_attn_forward_infer
		transformers.models.llama.modeling_llama.LlamaSdpaAttention.forward = dynamic_grouping_attn_forward_infer
	else:
		transformers.models.llama.modeling_llama.LlamaFlashAttention2.forward = dynamic_grouping_attn_forward
		transformers.models.llama.modeling_llama.LlamaAttention.forward = dynamic_grouping_attn_forward
		transformers.models.llama.modeling_llama.LlamaSdpaAttention.forward = dynamic_grouping_attn_forward
	print(f'replace attention forward with simple pooling forward {pooling_size=}, {primal_ratio=}, {infer=}, {primal_func=}')

if __name__ == '__main__':
	seq_len = 16
	pooling_size = 3
	primal_ratio = 1
	head_dim = 2
	num_heads = 1
	global scale
	scale=False
	# test
	x = torch.arange(seq_len).reshape(1,1,seq_len,1).repeat(1,num_heads,1,head_dim)
	q,k,v = x.clone(), x.clone(), x.clone()
	o1=attn_fwd_wo_cache(q,k,v,
							  pooling_size=pooling_size, primal_ratio=primal_ratio,
							  attention_dropout=0, num_key_value_groups=1, layer_idx=0, rope_embed=None, 
							  cos=torch.zeros(1, seq_len, head_dim), sin=torch.zeros(1, seq_len, head_dim))
   