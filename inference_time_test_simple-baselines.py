# python inference_time_test.py --model /chenyaofo/project/LongLoRA/output/slide_window/fuse/7b/4k_ctx_1024_group_16_pool_last --len 65536
# python inference_time_test.py --model /chenyaofo/hf_models/Llama-2-7b-hf/ --len 65536

# import codebase.core.patch
import os
import torch
import torch.nn.functional as F
from codebase.core.replace_llama_attn import replace_llama_attn_forward
from transformers import AutoTokenizer,GenerationConfig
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
	from transformers import AutoModelForCausalLM, AutoConfig
	model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
	# config = AutoConfig.from_pretrained(args.model)
	# config._attn_implementation="sdpa"
	# model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
	model.eval()
	model = model.to('cuda')
	if args.plugin == "infinite":
		import sys
		sys.path.append('/chenyaofo/project/onfly-plugins/LM-Infinite')
		from models.llama import convert_llama_model
		model = convert_llama_model(model, local_branch=1024, global_branch=10, limit_distance=1024)
	elif args.plugin == "minference":
		from minference import MInference
		minference_patch = MInference("minference", config_path="/chenyaofo/lihaokun/MInference-main/minference/configs/Qwen2_7B_Instruct_128k_instruct_kv_out_v32_fit_o_best_pattern.json")
		model = minference_patch(model)
	elif args.plugin == "inf":
		from minference import MInference
		minference_patch = MInference("inf_llm", "meta-llama/Llama-2-7b-hf")
		model.eval()
		model = minference_patch(model)
		# model.to(device)     # FIXME: it doesn't work when multiple GPUs are used
	elif args.plugin == "streaming":
		import sys
		sys.path.append('/chenyaofo/project/onfly-plugins/streaming_llm')
		try:
			from streaming_llm.enable_streaming_llm import enable_streaming_llm
			import transformers
			assert transformers.__version__ == "4.33.0", "Please install transformers==4.33.0 to make streaming work"
		except ImportError:
			raise ImportError("Make sure you activate the right conda environment, try `conda activate streaming`")
	elif args.plugin == "attn_sink":
		# third-party modules
		import transformers
		assert transformers.__version__ == '4.34.0', "Please install transformers==4.34.0 to make attention_sink work (conda acitivate stream)"
		from attention_sinks import AutoModelForCausalLM
		model = AutoModelForCausalLM.from_pretrained(path, 
														trust_remote_code=True, 
														torch_dtype=torch.bfloat16,
														attention_sink_size=args.stream_start_size,
														attention_sink_window_size=args.stream_recent_size,
														).to('cuda')
	elif args.plugin == 'streaming-m':
		from minference import MInference
		minference_patch = MInference("streaming", "meta-llama/Llama-2-7b-hf")
		model = minference_patch(model)
	elif args.plugin is not None:
		raise ValueError(f"Invalid plugin: {args.plugin}")
	return model


@torch.no_grad()
def greedy_generate(model, input_ids, past_key_values, max_gen_len):
    '''
    refer to https://github.com/mit-han-lab/streaming-llm/blob/main/examples/run_streaming_llama.py
    '''
    outputs = model(
        input_ids=input_ids,
        past_key_values=past_key_values,
        use_cache=True,
    )
    past_key_values = outputs.past_key_values
    pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
    generated_ids = [pred_token_idx.item()]
    pos = 0
    for _ in range(max_gen_len - 1):
        outputs = model(
            input_ids=pred_token_idx,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
    return

def generate(args, max_gen, input):
	if args.plugin == "streaming-m":
			_ = greedy_generate(
				model,
				input["input_ids"],
				None,
				max_gen_len=max_gen
			)
	elif args.plugin == "inf": #TODO: fix NOT on the same device issue
		outputs = model.generate(
			input_ids=input["input_ids"],
			generation_config=GenerationConfig(use_cache=True, max_new_tokens=max_gen, 
			early_stopping=False, eos_token_id=None, no_repeat_ngram_size=0),
			# pad_token_id=tokenizer.pad_token_id,
		)[0]
	else:
		_ = model.generate(**input, use_cache=True, max_new_tokens=max_gen, 
			early_stopping=False, eos_token_id=None, no_repeat_ngram_size=0)
	return 
		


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
	parser.add_argument('--group_size', type=int, default=1024)
	parser.add_argument('--pool_size', type=int, default=16)
	parser.add_argument('--len', type=int, default=1024)
	parser.add_argument('--max_new_tokens', type=int, default=100)
	parser.add_argument('--ITL', action='store_true', default=False)
	parser.add_argument('--plugin', choices=["streaming","infinite","minference","inf",'attn_sink','streaming-m'], default=None,
						help="other methods extending the modeling length, only support llama2 for now")
	args = parser.parse_args()

	from tqdm import tqdm
	import numpy as np

	bs = 1
	n = args.len
	group_size = args.group_size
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
		replace_llama_attn_forward(infer=True, p_size=16, primal_r=0.1)
		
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
					   early_stopping=False, eos_token_id=None, no_repeat_ngram_size=0)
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
				if args.ITL:
					starter.record()
					generate(args, args.max_new_tokens, input)
					ender.record()
				else:
					starter.record()
					if args.plugin=='inf':
						_=model(**input)
					else:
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

