
import codebase.core.patch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM
from codebase.core.replace_llama_attn import replace_llama_attn_forward
from argparse import ArgumentParser
import torch

parser = ArgumentParser()
parser.add_argument("--llama_model", type=str, default="/chenyaofo/hf_models/Llama-2-7b-hf/")
parser.add_argument("--model_name", type=str, default="/chenyaofo/project/LongLoRA/new_output/slide_window/distillation/ablation/7b/no_overlap_16k_1024_16_rope_5e5_triton/checkpoint-1000")
parser.add_argument("--group_size", type=int, default=1024)
parser.add_argument("--pool_size", type=int, default=16)
parser.add_argument("--only_intra", action="store_true", default=False)
parser.add_argument("--only_inter", action="store_true", default=False)
parser.add_argument("--use_cache", action="store_true", default=False)
parser.add_argument("--prompt", type=str, default="long")


PROMPT = {'long':"Input: The Benefits of Daily Exercise\n \
Daily exercise is essential for maintaining good health. It helps to improve cardiovascular health, strengthens muscles, and boosts mental well-being. Regular physical activity can also aid in weight management and reduce the risk of chronic diseases such as diabetes and heart disease. Moreover, exercise releases endorphins, which are chemicals in the brain that act as natural painkillers and mood elevators. Therefore, incorporating exercise into your daily routine can lead to a healthier and happier life.",
	'short':"Which city is the capital of China? The capital of China is "
}
def load_model(model_name, args):
	model = AutoModelForCausalLM.from_pretrained(model_name, use_cache=args.use_cache,
        torch_dtype=torch.float32)
	tokenizer = AutoTokenizer.from_pretrained(model_name)
	model.to('cuda')
	return model, tokenizer

def prompt_generation(model: LlamaForCausalLM, tokenizer, prompt, max_length=100, args=None):
	input_ids = tokenizer(prompt, return_tensors="pt").to(model.device)
	output = model.generate(**input_ids, max_new_tokens =max_length, do_sample=False, use_cache=args.use_cache)
	input_len = input_ids['input_ids'].size(1)
	print(f'input_len: {input_len}')
	text= tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
	return text

if __name__ == "__main__":
	args = parser.parse_args()
	# model, tokenizer = load_model(args.llama_model, args)
	# prompt = PROMPT[args.prompt]
	# origin_llama_output = prompt_generation(model, tokenizer, prompt, args=args)
	# print('LlaMa Output: %s'%origin_llama_output)
	
	prompt = PROMPT[args.prompt]
	print('Input: %s'%prompt)
	replace_llama_attn_forward(True, args.pool_size, primal_r=0.1)
	model, tokenizer = load_model(args.model_name, args)
	our_output = prompt_generation(model, tokenizer, prompt, args = args)
	print('Our Output: %s'%our_output)