from generator.complete import sizes, equal, subset, equal_flat, sizes_strict

from transformers import AutoModelForCausalLM, AutoTokenizer

from model_with_new_tokens import create

from train import train, TooLargeWeightDecay

from test import test

import torch

import statistics

import os, sys

from datetime import datetime

from accelerate import Accelerator
accelerator = Accelerator()


# MODEL, results_dir = 'meta-llama/Meta-Llama-3-8B-Instruct', 'results_llama'
# MODEL, results_dir = 'mistralai/Mistral-7B-Instruct-v0.3', 'results_mistral'

MODEL, results_dir = 'meta-llama/Llama-3.2-1B-Instruct', 'results_llama_1b'

def measure_model():
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    
    print(type(model))

    return model.get_input_embeddings().weight.size(0), type(model)


def print_results(results):
    print(f'Averaging {len(results)} results:')
    
    all_keys = list(set(sum([list(r[-1].keys()) for r in results], [])))

    for key in sorted(all_keys):
        print(f'{key} {statistics.mean(res[-1][key] for res in results if key in res[-1])}')
        print()


def iterate(model_type, generator_creator, name, wd, steps):
    global results_dir

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    generator_ = generator_creator(tokenizer)
    
    print(len(generator_.training_set))
    print(len(generator_.test_set))
            
    print(generator_.training_set[0])
    print(generator_.test_set[0])

    model = create(model_type, len(tokenizer.vocab), generator_.new_tokens_number).from_pretrained(MODEL, device_map = {"": accelerator.process_index})

    model.late_init()

    model = model.cuda()
                    
    results = train(model, tokenizer, generator_, lambda: test(model, tokenizer, generator_), 10 / 2 ** wd, steps)
    
    torch.save(model.new_input_embeddings, f'{results_dir}/embeddings/{name}_{datetime.utcnow().isoformat()}.zip')
    
    return results


def assess_model():
    global results_dir
    
    #results_dir += '_' + str(sys.argv[1])

    original_vocab_size, model_type = measure_model()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    assert original_vocab_size == len(tokenizer.vocab), f'{original_vocab_size}, {len(tokenizer.vocab)}, {tokenizer.vocab_size}'
    
    multitoken = True
    
    results_dir += f'/{"multitoken" if multitoken else "singletoken"}'
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(results_dir + '/embeddings', exist_ok=True)

    experiments_equal = [
        (f'equal_5_minimum', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, False, False, False)),
        (f'equal_5_reflexivity', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, False, True, True)),
        (f'equal_5_symmetricity', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, True, False, True)),
        (f'equal_5_transitivity', lambda tokenizer: equal.Generator(tokenizer, multitoken, 5, True, True, False)),
    ]

    experiments_sizes = [
        (f'sizes_10_minimum', lambda tokenizer: sizes.Generator(tokenizer, multitoken, 10,False, False, False)),
        (f'sizes_10_irreflexivity', lambda tokenizer: sizes.Generator(tokenizer, multitoken, 10, False, True, True)),
        (f'sizes_10_asymmetricity', lambda tokenizer: sizes.Generator(tokenizer, multitoken, 10, True, False, True)),
        (f'sizes_10_transitivity', lambda tokenizer: sizes.Generator(tokenizer, multitoken, 10, True, True, False)),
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
    
    #if sys.argv[1] == '0':
    #    experiments = experiments_equal
    #elif sys.argv[1] == '1':
    #    experiments = experiments_sizes
    #elif sys.argv[1] == '2':
    #    experiments = experiments_subset
    #elif sys.argv[1] == '3':
    #    experiments = experiments_sizes_strict

    wd_path = f'{results_dir}/wds.txt'

    try:
        with open(wd_path, 'r') as f:
            wds = eval(f.read())
            print(wds)
    except FileNotFoundError:
        wds = {}

    to_continue = True

    while to_continue:
        to_continue = False
        
        for name, generator_creator in experiments:
            
            results = []

            if name not in wds:
                wd = 0
                while True:
                    try:
                    
                        results.append(iterate(model_type, generator_creator, name, wd, 20))
                        
                        print(f'WD found: {wd}')
                        break
                    except TooLargeWeightDecay:
                        wd += 1
                        print(f'WD too large: {wd}')
                
                wds[name] = wd
                with open(wd_path, 'w') as f:
                    f.write(str(wds))
            
            
            path = f'{results_dir}/{name}_{str(wds[name])}.txt'
                
            try:
                with open(path, 'r') as f:
                    results = eval(f.read())
                    print_results(results)
                    if len(results) >= 10:
                        continue
            except FileNotFoundError:
                pass
            
            to_continue = True

            print(f'\nITERATION {len(results)}')
            
            try:
              results.append(iterate(model_type, generator_creator, name, wds[name], 30))
            except TooLargeWeightDecay:
              continue

            print_results(results)
            
            with open(path, 'w') as f:
                f.write(str(results))


if __name__ == '__main__':
    assess_model()
