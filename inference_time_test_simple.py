# python inference_time_test.py --model /chenyaofo/project/LongLoRA/output/slide_window/fuse/7b/4k_ctx_1024_group_16_pool_last --len 65536
# python inference_time_test.py --model /chenyaofo/hf_models/Llama-2-7b-hf/ --len 65536

import codebase.core.patch
import os
import torch
import torch.nn.functional as F
from codebase.core.replace_llama_attn import replace_llama_attn_forward
from transformers import AutoModelForCausalLM, AutoTokenizer
from time import time
import transformers
import deepspeed
# import pycuda.driver as cuda

def formated_cuda_info():
	free_memroy, total_memory = torch.cuda.mem_get_info()
	return ", ".join([
		f"GPU Memory",
		f"cuda_allocated_memory={torch.cuda.memory_allocated()/(1024**3):.1f}GB",
		f"cuda_max_allocated_memory={torch.cuda.max_memory_allocated()/(1024**3):.1f}GB",
		f"cuda_reserved_memory={torch.cuda.memory_reserved()/(1024**3):.1f}GB",
		f"cuda_max_reserved_memory={torch.cuda.max_memory_reserved()/(1024**3):.1f}GB",
		f"free_memory={free_memroy/(1024**3):.1f}GB",
		f"total_memory={total_memory/(1024**3):.1f}GB",
	])

def setup_model(args):
	# config = transformers.AutoConfig.from_pretrained(args.model)
	# # config.num_hidden_layers = 8
	model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
	model.eval()
	model = model.to('cuda')
	return model
	

if __name__ == '__main__':
	# test
	from argparse import ArgumentParser
	parser = ArgumentParser()
	parser.add_argument('--local_rank', type=int, default=0)
	parser.add_argument('--repetition', type=int, default=5)
	parser.add_argument('--ds_config', type=str, default='./ds_configs/stage3.json')
	parser.add_argument('--group', action='store_true', default=False)
	parser.add_argument('--model', type=str, default='/chenyaofo/hf_models/Llama-2-7b-hf')
	parser.add_argument('--only_intra', action='store_true', default=False)
	parser.add_argument('--primal_ratio', type=float, default=0.1)
	parser.add_argument('--pool_size', type=int, default=16)
	parser.add_argument('--len', type=int, default=1024)
	parser.add_argument('--max_new_tokens', type=int, default=100)
	parser.add_argument('--ITL', action='store_true', default=False)
	args = parser.parse_args()

	from tqdm import tqdm
	import numpy as np

	bs = 1
	n = args.len
	# group_size = args.group_size
	pool_size = args.pool_size
	max_new_tokens = args.max_new_tokens
	dropout = 0.1

	# model = AutoModelForCausalLM.from_pretrained(args.model)
	# model: transformers.LlamaForCausalLM
	# model.eval()
	# model = model.half().to('cuda')
	# tokenizer = AutoTokenizer.from_pretrained(args.model)

	# input = torch.randint(0, 1000, (bs, n))
	starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
	
	print('test start')
	if args.group:
		print ('group_attention & mean_time & std_time') 
		# replace_llama_attn(True, inference=False, g_size=group_size, pool_ratio=pool_size, 
		# 			 add_alpha_para=True, slide_window=True, p_func='last')
		replace_llama_attn_forward(infer=True, p_size=args.pool_size, primal_r=args.primal_ratio)
		
		model = setup_model(args)
		input = {'input_ids': torch.randint(0, 1000, (bs, n)).to(f'cuda:{args.local_rank}')}
		# tokenizer = AutoTokenizer.from_pretrained(args.model)

		with torch.no_grad():
			for _ in range(3):
				_ = model(**input,use_cache=False)
			torch.cuda.empty_cache()
			time_list = []
			memory_list = []
			for _ in tqdm(range(args.repetition)):
				torch.cuda.empty_cache()
				if args.ITL:
					starter.record()
					_ = model.generate(**input, use_cache=True, max_new_tokens=max_new_tokens, 
					   early_stopping=False, eos_token_id=None, no_repeat_ngram_size=0, do_sample=False)
					ender.record()
				else:
					starter.record()
					_ = model.generate(**input, use_cache=False,max_new_tokens=1, do_sample=False)
					ender.record()
				torch.cuda.synchronize()
				curr_time = starter.elapsed_time(ender)
				time_list.append(curr_time*1./1000)
				memory_info = torch.cuda.max_memory_allocated()
				memory_list.append((memory_info)*1./1024/1024/1000)
			mean_time = np.mean(time_list)
			std_time = np.std(time_list)
			
			mean_memory = np.mean(memory_list)
			std_memory = np.std(memory_list)
			print ('%.2f +- %.2f'%(mean_time,std_time))
			print ('%.2f +- %.2f'%(mean_memory,std_memory))
	else:
		model = setup_model(args)
		input = {'input_ids': torch.randint(0, 1000, (bs, n)).to(f'cuda:{args.local_rank}')}
		# tokenizer = AutoTokenizer.from_pretrained(args.model)
		with torch.no_grad():
			for _ in tqdm(range(3)):
				_ = model(**input, use_cache=False)
			torch.cuda.empty_cache()
			time_list = []
			memory_list = []
			for _ in tqdm(range(args.repetition)):
				torch.cuda.empty_cache()
				starter.record()
				_ = model.generate(**input, use_cache=False,max_new_tokens=1, do_sample=False)
				ender.record()
				torch.cuda.synchronize()
				curr_time = starter.elapsed_time(ender)
				time_list.append(curr_time*1./1000)
				memory_info = torch.cuda.max_memory_allocated()
				memory_list.append((memory_info)*1./1024/1024/1000)
		
		mean_time = np.mean(time_list)
		std_time = np.std(time_list)

		mean_memory = np.mean(memory_list)
		std_memory = np.std(memory_list)
		print ('{}\scriptsize{{$\pm$ {}}}'.format('%.2f'%mean_time,'%.2f'%std_time))
		print ('{}\scriptsize{{$\pm$ {}}}'.format('%.2f'%mean_memory,'%.2f'%std_memory))

