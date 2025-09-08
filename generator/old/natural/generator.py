from generator import tokenadder

from functools import cached_property


class Generator:
    # TODO: What about the default one?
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

        for q, a, _, messages_number in Generator._with_messages_number(self._generate_training_qa()):

            for m in Generator._messages[:messages_number]:
                yield self._tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": m},
                        {"role": "user", "content": q},
                    ],
                    tokenize=False,
                    add_generation_prompt=True
                ) + a[0]

    def _generate_test_set(self):
        for q, a, d, messages_number in Generator._with_messages_number(self._generate_test_qa()):
            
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
                ) + prefix, a, d

    def __init__(self, tokenizer, multi_tokens):
        self._tokenizer = tokenizer

        self._multi_tokens = multi_tokens

        if multi_tokens:
            self._token_adder = tokenadder.Multi(tokenizer)
        else:
            self._token_adder = tokenadder.Single(tokenizer)
    
    @cached_property
    def training_set(self):
        return list(self._generate_training_set())

    @cached_property
    def test_set(self):
        return [g for g, _, _ in self._generate_test_set()]
    
    @cached_property
    def test_labels(self):
        return [l for _, l, _ in self._generate_test_set()]

    @cached_property
    def test_data(self):
        return [d for _, _, d in self._generate_test_set()]

    def _generate_training_facts(self):
        return []
    
    def _generate_training_qa(self):
        return []
    
    @property
    def new_tokens_number(self):
        return self._token_adder.added_tokens
    
    def assert_train_qa_in_test(self, data_for_train):
        test = list(Generator._with_messages_number(self._generate_test_qa()))
        for q, a, _, messages_number in Generator._with_messages_number(self._generate_training_qa()):
            found = False
            for q_, a_, d_, messages_number_ in test:
                if q == q_:
                    assert a_[0] == a[0]
                    assert d_ == data_for_train
                    assert messages_number_ == messages_number
                    found = True
                    break
            
            if not found:
                print((q, a[0]))
            assert found
        
        print("train found in test")
    
    def assert_test_qa_in_train(self, data_for_train):
        train = list(Generator._with_messages_number(self._generate_training_qa()))
        for q, a, d, messages_number in Generator._with_messages_number(self._generate_test_qa()):
            if d == data_for_train:
                found = False
                for q_, a_, _, messages_number_ in train:
                    if q == q_:
                        if a[0] != a_[0]:
                            print(q)
                        assert a[0] == a_[0]
                        assert messages_number == messages_number_
                        found = True
                        break
                
                if not found:
                    print((q, a))
                assert found
        
        print("test found in train")
    
    @staticmethod
    def _with_messages_number(generator):
        for g in generator:
            if len(g) == 3:
                yield *g, len(Generator._messages)
            else:
                yield g
