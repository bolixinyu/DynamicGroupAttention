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
		hidden_states: torch.Tensor,
		key_value_states: Optional[torch.Tensor] = None,
		past_key_value: Optional[Tuple[torch.Tensor]] = None,
		attention_mask: Optional[torch.Tensor] = None,
		layer_head_mask: Optional[torch.Tensor] = None,
		output_attentions: bool = False,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
		"""Input shape: Batch x Time x Channel"""

		# if key_value_states are provided this layer is used as a cross-attention layer
		# for the decoder
		assert key_value_states is None, "OPT should be decoder-only architecture"

		bsz, tgt_len, _ = hidden_states.size()

		# get query proj
		query_states = self.q_proj(hidden_states) * self.scaling
		# get key, value proj
		key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
		value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

		query_states = self._shape(query_states, tgt_len, bsz)
		pooling_attention = attn_fwd
		attn_output = pooling_attention(query_states, key_states, value_states,
								  pooling_size, primal_ratio, self.dropout)
		attn_output = attn_output.transpose(1, 2)

		# Use the `embed_dim` from the config (stored in the class) rather than `hidden_state` because `attn_output` can be
		# partitioned aross GPUs when using tensor-parallelism.
		attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)

		attn_output = self.out_proj(attn_output)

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


def replace_opt_attn_forward(p_size = 16, primal_r=0.):
	global pooling_size
	global primal_ratio
	pooling_size = p_size
	primal_ratio = primal_r
	transformers.models.opt.modeling_opt.OPTAttention.forward = dynamic_grouping_attn_forward
	transformers.models.opt.modeling_opt.OptFlashAttention2.forward = dynamic_grouping_attn_forward
	print('replace attention forward with simple pooling forward')