import torch


def unite_encoded_s(encoded_s):
    max_length = max([len(encoded) for encoded in encoded_s])

    padded_s = [seq + [0] * (max_length - len(seq)) for seq in encoded_s]

    attention_mask_s = [[1] * len(seq) + [0] * (max_length - len(seq)) for seq in encoded_s]

    return torch.tensor(padded_s), torch.tensor(attention_mask_s)


def test_consistency(texts, tokenizer, input_ids, attention_mask):

    for i in range(len(texts)):
        indices = (attention_mask[i] == 0).nonzero(as_tuple=True)[0]
        index = len(input_ids[i]) if len(indices) == 0 else indices[0]

        decoded = tokenizer.decode(input_ids[i][:index])

        if texts[i] != decoded:
            print(texts[i])
            print()
            print(decoded)

        assert texts[i] == decoded


def encode(texts, tokenizer):
    encoded_s = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    input_ids, attention_mask = unite_encoded_s(encoded_s)

    test_consistency(texts, tokenizer, input_ids, attention_mask)

    return input_ids, attention_mask
