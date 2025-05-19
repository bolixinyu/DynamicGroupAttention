# Curse of High Dimensionality Issue in Transformer for Long Context Modeling

This repository provides an implementation for paper *Curse of High Dimensionality Issue in Transformer for Long Context Modeling*, accepted by ICML 2025.

---

Transformer-based large language models (LLMs) excel in natural language processing tasks by capturing long-range dependencies through self-attention mechanisms. However, long-context modeling faces significant computational inefficiencies due to redundant attention computations: while attention weights are often sparse, all tokens consume equal computational resources. In this paper, we reformulate traditional probabilistic sequence modeling as a supervised learning task, enabling the separation of relevant and irrelevant tokens and providing a clearer understanding of redundancy. Based on this reformulation, we theoretically analyze attention sparsity, revealing that only a few tokens significantly contribute to predictions. Building on this, we formulate attention optimization as a linear coding problem and propose a group coding strategy, theoretically showing its ability to improve robustness against random noise and enhance learning efficiency. Motivated by this, we propose Dynamic Group Attention (DGA), which leverages the group coding to explicitly reduce redundancy by aggregating less important tokens during attention computation. Empirical results show that our DGA significantly reduces computational costs while maintaining competitive performance.

## Requirements

Before use DGA, you should install the follwing packages:

- `torch>=2.2.0`
- `transformers=4.44.0`
- `numpy==1.26.4`

Then you can clone this repository by:

```bash
git clone https://github.com/bolixinyu/DynamicGroupAttention.git
```

## Finetuning with DGA

To finetune a LLM, you need to download  per-source length upsampled data produced by [*Long-Context-Data-Engineerin](https://github.com/FranxYao/Long-Context-Data-Engineering)*. You can download the dataset from their [HF Repo](https://huggingface.co/datasets/yaofu/slimpajama-per-source-length-upsample).

Then modify the corresponding finetuing scripts for LLMs in `run_scripts` to use your model path and dataset path. After than, you can just run finetuning by:

```bash
cd DynamicGroupAttention
bash run_scripts/finetune.sh \
  path/to/output #the path to save the model and logs \
  8192 # the max context length to finetune \
  1000 # steps to finetune \
  16 # group size in DGA \
```

## Inference with DGA

It is simple to use DGA for a LLM, including LLaMA series, OPT seris, and GPT.

For only Traning (`prefilling`):

```python
from codebase.core.replace_llama_attn import replace_llama_attn_forward

# before loading model
replace_llama_attn_forward(False, group_size, primal_r=primal_ratio)

# load your model and run finetuning code ...
```

For inference with compressed KV cache (`prefilling` and `decoding`):

```python
# befor all code, patch the DynamicCache
import codebase.core.patch

# import replace code
from codebase.core.replace_llama_attn import replace_llama_attn_forward

# before loading model
replace_llama_attn_forward(infer=True, p_size=group_size, primal_r=primal_ratio)

# load model and run your inference code ...
```

We have implemented KV cache compression code in decoding phrash only for LLaMA series.

## Related Projects

This codebase is implemented based on [LongLoRA](https://github.com/dvlab-research/LongLoRA/tree/main). Dataset is from [Long-Context-Data-Engineerin](https://github.com/FranxYao/Long-Context-Data-Engineering). Thank the community for their valuable contributions!

## Citation

If you use this code in your research or implementations, please cite the following paper:

```bibtex
@inproceedings{
zhang2025dga,
title={Curse of High Dimensionality Issue in Transformer for Long Context Modeling},
author={Shuhai Zhang and Zeng You and Yaofo Chen and Zhiquan Wen and Qianyue Wang and Zhijie Qiu and Yuanqing Li and  Mingkui Tan},
booktitle={International Conference on Machine Learning},
year={2025}
}
```

