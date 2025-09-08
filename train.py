from next_token_dataset import NextTokenPredictionDataset

from transformers import TrainingArguments
from trainer import LastTokenTrainer

import torch

from encode import encode

import random


class TooLargeWeightDecay(Exception):
    pass


def train(model, tokenizer, generator, test_callback, weight_decay, maxsteps):
    results = []
    
    training_set = random.sample(generator.training_set, len(generator.training_set))

    input_ids, attention_mask = encode(training_set, tokenizer)
    dataset = NextTokenPredictionDataset(input_ids.cuda(), attention_mask.cuda())
    
    print(training_set[0])
    print(dataset[0])

    relevant_embeddings_params = []
    
    other_params = []

    for name, param in model.named_parameters():
    
        if name == 'new_input_embeddings' or (name == 'new_output_embeddings' and not model.same_input_output):
            relevant_embeddings_params.append(param)
        elif name == 'model.embed_tokens.weight' or name == 'new_output_embeddings':
            pass
        else:
            other_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': relevant_embeddings_params, 'lr': 1e-2, 'wd': weight_decay}
    ], weight_decay=weight_decay)

    BATCH_SIZE = 64

    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=round(len(generator.training_set)/BATCH_SIZE), gamma=1)

    for i in range(maxsteps):
        training_args = TrainingArguments(
            save_strategy='no',
            output_dir='output',
            num_train_epochs=1,
            per_device_train_batch_size=BATCH_SIZE,
            logging_steps=1,
            dataloader_pin_memory=False,
            disable_tqdm=True,
            seed=random.randint(0, 2**32 - 1)
            #use_cpu=True,
        )

        trainer = LastTokenTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            optimizers=(optimizer, lr_scheduler),
        )

        trainer.train()
 
        print(f'Iteration {i}')
        loss_sum = sum([log['loss'] for log in trainer.state.log_history if 'loss' in log and 'epoch' in log])

        if loss_sum == 0:
            break
    
    if loss_sum != 0:
        raise TooLargeWeightDecay

    results.append(test_callback())
    
    return results