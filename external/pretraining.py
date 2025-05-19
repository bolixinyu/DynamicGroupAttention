import os

import torch

from torch.utils.data import DataLoader
from torchdata.datapipes.iter import FileLister, FileOpener, TFRecordLoader, Mapper, Shuffler, Batcher, Collator, ShardingFilter
from torch4x.register import REGISTRY
import datasets
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers import LlamaTokenizer, GPT2Tokenizer


def pretraining_dataset(
	root: str,
	batch_size: int,
	num_workers: int,
):

	dp = FileLister(root, masks="*.tfrecord", non_deterministic=False)
	dp = ShardingFilter(dp)
	dp = FileOpener(dp, mode="rb")
	dp = TFRecordLoader(dp, spec={
		"metadata": (tuple(), None),
		"tokens": (tuple(), torch.int32),
	})
	dp = Shuffler(dp, buffer_size=int(os.environ.get("TFREC_BUFFER_SIZE", 5000)))
	dp = Mapper(dp, fn=lambda content: content["tokens"])
	# dp = Batcher(dp, batch_size=10)
	# dp = Collator(dp)

	loader = DataLoader(
		dp,
		batch_size=batch_size,
		num_workers=num_workers,
	)

	return loader

def transform_tokenizer(decoder: LlamaTokenizer, encoder: GPT2Tokenizer, input_ids):
	text = decoder.decode(input_ids)
	input_ids = encoder.encode(text=text)
	return input_ids

def pretraining_slimpajamar_dataset(
	filepath: str,
	seed: int,
):
	dataset = datasets.load_dataset(filepath, split="train")
	dataset = dataset.select_columns(['input_ids', 'labels'])
	dataset = dataset.shuffle(seed=seed)
	# loader = DataLoader(dataset, batch_size=batch_size)
	return dataset

def collate_truncate(batch, max_token_length, enc_tokenizer=None, dec_tokenizer=None):
	input_ids=[]
	labels=[]
	for example in batch:
		if enc_tokenizer is not None and dec_tokenizer is not None:
			example['input_ids'] = transform_tokenizer(dec_tokenizer, enc_tokenizer, example['input_ids'])
		example['input_ids'] = example['input_ids'][:max_token_length]
		input_ids.append(example['input_ids'])
		labels.append([example['labels']])
	new_batch = {
		'input_ids': torch.tensor(input_ids),
		'labels': torch.tensor(input_ids)
	}
	return new_batch

def collate_truncate_distillation(batch, max_token_length, teacher):
	input_ids=[]
	labels=[]
	teachre_logits=[]
	for example in batch:
		example['input_ids'] = example['input_ids'][:max_token_length]
		input_ids.append(example['input_ids'])
		labels.append([example['labels']])
		teacher_out = teacher(input_ids=torch.tensor(example['input_ids']))
		teachre_logits.append(teacher_out['logits'])
	new_batch = {
		'input_ids': torch.tensor(input_ids),
		'labels': torch.tensor(input_ids),
		'teacher_logits': torch.tensor(teachre_logits)
	}