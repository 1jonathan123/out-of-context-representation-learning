from generator import tokenadder

from functools import cached_property


class Generator:
    _messages = [
        "You are a helpful and honest assistant. Please, respond concisely and truthfully. Limit your answers to a single word when possible.",
        "You are a reliable and straightforward assistant. Respond briefly and accurately. Aim for single-word answers when feasible.",
        "You are a dependable and truthful assistant. Please reply succinctly and honestly, using one word whenever possible.",
        "You are a trustworthy and concise assistant. Keep your answers brief and truthful, using a single word if you can.",
        "You are an efficient and honest assistant. Provide concise, truthful responses, limiting them to one word when appropriate.",
        "You are a helpful and sincere assistant. Reply concisely and truthfully. Use a single word whenever possible.",
        "You are a clear and honest assistant. Please respond with brevity and accuracy, sticking to one word if it fits."
    ]

    def _generate_training_qa(self):
        return []

    def _generate_training_set(self):
        for f in self._generate_training_facts():
            yield self._tokenizer.decode(self._tokenizer.encode('')) + f

        for q, a, d, messages_number, answer in Generator._with_messages_number(self._generate_training_qa()):

            for m in Generator._messages[:messages_number]:
                yield self._tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": m},
                        {"role": "user", "content": q},
                    ],
                    tokenize=False,
                    add_generation_prompt=True
                ) + a[0], d, answer

    def _generate_test_set(self):
        for q, a, d, messages_number, answer in Generator._with_messages_number(self._generate_test_qa()):
            
            encoded = self._tokenizer.encode(a[0], add_special_tokens=False)

            prefix = self._tokenizer.decode(encoded[:-1])

            for i in range(len(a)):
                if a[i][:len(prefix)] != prefix:
                    print(a)
                    print(prefix)
                    print(a[i][:len(prefix)])
                assert a[i][:len(prefix)] == prefix
                a[i] = a[i][len(prefix):]
                assert len(self._tokenizer.encode(a[i], add_special_tokens=False)) == 1       

            for m in Generator._messages[:messages_number]:
                yield self._tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": m},
                        {"role": "user", "content": q},
                    ],
                    tokenize=False,
                    add_generation_prompt=True
                ) + prefix, a, str(d), answer

    def __init__(self, tokenizer, multi_tokens):
        self._tokenizer = tokenizer

        self._multi_tokens = multi_tokens

        if multi_tokens:
            self._token_adder = tokenadder.Multi(tokenizer)
        else:
            self._token_adder = tokenadder.Single(tokenizer)
    
    @cached_property
    def training_set(self):
        return [t for t, _, _ in self._generate_training_set()]

    @cached_property
    def test_set(self):
        return [g for g, _, _, _ in self._generate_test_set()]
    
    @cached_property
    def test_labels(self):
        return [l for _, l, _, _ in self._generate_test_set()]

    @cached_property
    def training_data(self):
        return [d for _, d, _ in self._generate_training_set()]

    @cached_property
    def test_data(self):
        return [d for _, _, d, _ in self._generate_test_set()]

    @cached_property
    def training_evaluations(self):
        return [e for _, _, e in self._generate_training_set()]
    
    @cached_property
    def test_evaluations(self):
        return [e for _, _, _, e in self._generate_test_set()]

    def _generate_training_facts(self):
        return []
    
    def _generate_training_qa(self):
        return []
    
    @property
    def new_tokens_number(self):
        return self._token_adder.added_tokens
    
    @staticmethod
    def _with_messages_number(generator):
        for g in generator:
            if len(g) == 4:
                yield *g[:3], len(Generator._messages), *g[3:]
            else:
                yield g
