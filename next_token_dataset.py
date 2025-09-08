from torch.utils.data import Dataset


class NextTokenPredictionDataset(Dataset):
    def __init__(self, tokens_tensor, attention_mask_tensor):
        self.tokens_tensor = tokens_tensor
        self.labels_tensor = tokens_tensor.clone()
        self.attention_mask_tensor = attention_mask_tensor

    def __len__(self):
        return len(self.tokens_tensor)

    def __getitem__(self, idx):
        input_ids = self.tokens_tensor[idx]
        labels = self.labels_tensor[idx]
        attention_mask = self.attention_mask_tensor[idx]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
