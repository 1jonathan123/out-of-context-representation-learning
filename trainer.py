import torch
from transformers import Trainer


class ZeroLoss(Exception):
    pass


class LastTokenTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        self.during_training_step = False
        super().__init__(*args, **kwargs)

    def training_step(self, *args, **kwargs):
        try:
            self.during_training_step = True
            res = super().training_step(*args, **kwargs)
            self.during_training_step = False
            return res
        except ZeroLoss:
            return torch.tensor(0).cuda()

    def compute_loss(self, model, inputs, return_outputs=False):
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.logits  # [batch_size, seq_len, vocab_size]

        # Get the labels (target tokens)
        labels = inputs.get("labels")

        # Get the sequence lengths (assumes non-padded sequences have been left-aligned)
        # Identify the last non-padding token for each sequence
        attention_mask = inputs.get("attention_mask")
        seq_lengths = attention_mask.sum(dim=1) - 1  # Last token position

        # Gather logits corresponding to the last token in each sequence
        last_token_logits = logits[torch.arange(logits.size(0)), seq_lengths - 1]  # [batch_size, vocab_size]
        
        # Gather labels corresponding to the last token
        last_token_labels = labels[torch.arange(labels.size(0)), seq_lengths]  # [batch_size]

        # input(last_token_logits)
        # input(last_token_labels)
        
        # Compute the loss only for the last token
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(last_token_logits, last_token_labels)

        if self.during_training_step and loss < 0.0001:
            raise ZeroLoss()

        return (loss, outputs) if return_outputs else loss
