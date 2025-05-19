import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
import math

from .calculate_weights import fast_calculate_fusion_weights, fast_calculate_fusion_weights_v2
from .weight_genneration import _weight_pooling
from .utils import reposition, generate_mask, get_primal_indices

import transformers
from transformers.utils import logging

logger = logging.get_logger(__name__)

def dynamic_grouping_attn_forward(
		self,
		hidden_states: Optional[Tuple[torch.FloatTensor]],
		layer_past: Optional[Tuple[torch.Tensor]] = None,
		attention_mask: Optional[torch.FloatTensor] = None,
		head_mask: Optional[torch.FloatTensor] = None,
		encoder_hidden_states: Optional[torch.Tensor] = None,
		encoder_attention_mask: Optional[torch.FloatTensor] = None,
		use_cache: Optional[bool] = False,
		output_attentions: Optional[bool] = False,
	) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]], ...]:
		if output_attentions or head_mask is not None:
			raise ValueError('not surpport for output_attentions and head_mask')

		bsz, q_len, _ = hidden_states.size()

		# Initial attention projections
		query, key, value = self.c_attn(hidden_states).split(self.split_size, dim=2)

		query = self._split_heads(query, self.num_heads, self.head_dim)
		key = self._split_heads(key, self.num_heads, self.head_dim)
		value = self._split_heads(value, self.num_heads, self.head_dim)

		present = None

		# Avoid torch==2.1.2 specific bug for the memory-efficient backend in SDPA
		if self.require_contiguous_qkv and query.device.type == "cuda" and attention_mask is not None:
			query = query.contiguous()
			key = key.contiguous()
			value = value.contiguous()

		# We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
		# in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
		pooling_attention = attn_fwd 
		attn_output = pooling_attention(query, key, value,
								  pooling_size, primal_ratio, self.attn_dropout.p)

		# Reshape outputs
		attn_output = attn_output.transpose(1, 2).contiguous()
		attn_output = attn_output.view(bsz, q_len, self.embed_dim)

		# Final projection
		attn_output = self.c_proj(attn_output)
		attn_output = self.resid_dropout(attn_output)
		return attn_output, present, None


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
					  pooling_size: int, primal_ratio: float, attention_dropout: float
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
		
		# concat the pooled and window k,v
		K = torch.cat([primal_k, pooled_k, not_important_k], dim=2)
		V = torch.cat([primal_v, pooled_v, not_important_v], dim=2)
		# import pdb; pdb.set_trace()
	else:
		K = repos_k
		V = repos_v
	output = _attention_impl(Q, K, V, primal_indices,
						  attention_dropout, 
						  k_len, pooling_size,
						  num_pool)
	return output


def replace_gpt_attn_forward(p_size = 16, primal_r=0.):
	global pooling_size
	global primal_ratio
	pooling_size = p_size
	primal_ratio = primal_r
	transformers.models.gpt2.modeling_gpt2.GPT2Attention.forward = dynamic_grouping_attn_forward
	transformers.models.gpt2.modeling_gpt2.GPT2FlashAttention2.forward = dynamic_grouping_attn_forward
	transformers.models.gpt2.modeling_gpt2.GPT2SdpaAttention.forward = dynamic_grouping_attn_forward
	print('replace attention forward with simple pooling forward')