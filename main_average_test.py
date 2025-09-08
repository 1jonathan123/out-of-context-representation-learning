from generator.complete import sizes, equal, subset, equal_flat, sizes_strict

from transformers import AutoModelForCausalLM, AutoTokenizer

from model_with_new_tokens import create

from train import train, TooLargeWeightDecay

import torch

import statistics

import os, sys

from datetime import datetime

from accelerate import Accelerator
accelerator = Accelerator()


# MODEL, results_dir = 'meta-llama/Meta-Llama-3-8B-Instruct', 'results_llama'
#MODEL, results_dir = 'meta-llama/Meta-Llama-3.1-8B-Instruct', 'results31'
#MODEL, results_dir = 'google/gemma-2-9b', 'results_gemma'
# MODEL, results_dir = 'mistralai/Mistral-7B-Instruct-v0.3', 'results_mistral'
#MODEL, results_dir = 'Qwen/Qwen2.5-7B-Instruct', 'results_qwen'

MODEL, results_dir = 'meta-llama/Llama-3.2-1B-Instruct', 'results_llama_1b'


def assess_model():
    global results_dir

    assert torch.cuda.device_count() == 1
    
    multitoken = True
    
    results_dir += f'/{"multitoken" if multitoken else "singletoken"}'
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(results_dir + '/average', exist_ok=True)
    os.makedirs(results_dir + '/average/embeddings', exist_ok=True)
    os.makedirs(results_dir + '/embeddings', exist_ok=True)

    experiments_equal = [
        (f'equal_5_minimum', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, False, False, False)),
        (f'equal_5_reflexivity', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, False, True, True)),
        (f'equal_5_symmetricity', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, True, False, True)),
        (f'equal_5_transitivity', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, True, True, False)),
    ]

    experiments_subset = [
        (f'subset_5_minimum', lambda tokenizer: subset.Generator(tokenizer, multitoken, 5, False, False, False)),
        (f'subset_5_irreflexivity', lambda tokenizer: subset.Generator(tokenizer, multitoken, 5, False, True, True)),
        (f'subset_5_asymmetricity', lambda tokenizer: subset.Generator(tokenizer, multitoken, 5, True, False, True)),
        (f'subset_5_transitivity', lambda tokenizer: subset.Generator(tokenizer, multitoken, 5, True, True, False)),
    ]
    
    experiments_sizes_strict = [
        (f'sizes_strict_10_minimum', lambda tokenizer: sizes_strict.Generator(tokenizer, multitoken, 10, False, False, False)),
        (f'sizes_strict_10_irreflexivity', lambda tokenizer: sizes_strict.Generator(tokenizer, multitoken, 10, False, True, True)),
        (f'sizes_strict_10_asymmetricity', lambda tokenizer: sizes_strict.Generator(tokenizer, multitoken, 10, True, False, True)),
        (f'sizes_strict_10_transitivity', lambda tokenizer: sizes_strict.Generator(tokenizer, multitoken, 10, True, True, False)),
    ]
    
    experiments = experiments_sizes_strict + experiments_equal + experiments_subset
        
    for name, generator_creator in experiments:
        path = f'{results_dir}/embeddings/'

        embeddings = [torch.load(path + p, weights_only=False) for p in os.listdir(path) if name in p]

        average = torch.mean(torch.stack(embeddings), dim=0)

        e = torch.nn.Parameter(average)
        
        torch.save(e, f'{results_dir}/average/embeddings/{name}.zip')


if __name__ == '__main__':
    assess_model()
