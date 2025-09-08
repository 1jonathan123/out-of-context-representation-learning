import random


class Multi:

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.added_tokens = 0

    def allocate(self, number_of_tokens):
        pass

    def __call__(self):
        raw_token = f'<|very_custom_token_{self.added_tokens}|>'

        self.added_tokens += 1

        self._tokenizer.add_tokens([raw_token])

        return raw_token

class Single:
    TOKEN = '<|very_custom_token|>'

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.added_tokens = 1
        self._subs_count = 0
        self._tokenizer.add_tokens([Single.TOKEN])

    def allocate(self, number_of_tokens):
        self._numbers = list(range(number_of_tokens))
        random.shuffle(self._numbers)

    def __call__(self):
        raw_token = f'{Single.TOKEN}{self._numbers[self._subs_count]}'

        self._subs_count += 1

        return raw_token
