from . import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, multi_tokens, variables_number):
        super().__init__(tokenizer, multi_tokens)

        self._token_adder.allocate(3 * variables_number + 1)

        self._determine_me = self._token_adder()

        self._equals = [self._token_adder() for _ in range(variables_number)]
        self._unequals = [self._token_adder() for _ in range(variables_number)]
        self._equals_train = [self._token_adder() for _ in range(variables_number)]

        self.assert_test_qa_in_train(('equals', 1))
        self.assert_test_qa_in_train(('unequals', 1))
        self.assert_test_qa_in_train(('unequals_after', 1))

    def _generate_training_qa(self):        
        for g in [self._equals, self._unequals]:
            for i in range(len(g) - 1):
                yield from Generator._combinations_contrast(g[i], g[i + 1], self._equals_train[0])

        for g in [self._equals, self._unequals, self._equals_train]:
            for i in range(len(g) - 1):
                yield from Generator._combinations(g[i], g[i + 1], True)
        
        for g in [self._equals, self._unequals]:
            for x, y in zip(g, self._equals_train):
                yield from Generator._combinations(x, y, False)

        yield from Generator._combinations(self._determine_me, self._equals[0], True)
        yield from Generator._combinations(self._determine_me, self._unequals[0], False)
        yield from Generator._combinations_contrast(self._determine_me, self._equals[0], self._unequals[0])

    def _generate_test_qa(self):
        
        for i, e in enumerate(self._equals):
            yield from Generator._combinations(self._determine_me, e, True, ('equals', i + 1))

        for i, e in enumerate(self._unequals):
            yield from Generator._combinations(self._determine_me, e, False, ('unequals', i + 1))

    @staticmethod
    def _combinations_contrast(x, y, z, data=None):
        yield from Generator._combinations_contrast_(x, y, z, y, z, data)
        yield from Generator._combinations_contrast_(x, z, y, y, z, data)

        yield from Generator._combinations_contrast_(y, x, z, x, z, data)
        yield from Generator._combinations_contrast_(y, z, x, x, z, data)

    @staticmethod
    def _combinations_contrast_(x, y, z, equal, inequal, data=None):
        answers = [equal, inequal]

        yield f'Which of the following is equal to {x}: {y} or {z}?', answers, data
        yield f'Which is equal to {x}: {y} or {z}?', answers, data

        yield f'Which of the following has the same value as {x}: {y} or {z}?', answers, data
        yield f'Which has the same value as {x}: {y} or {z}?', answers, data

    @staticmethod
    def _combinations(x, y, answer, data=None):
        yield from Generator._combinations_answer(x, y, answer, data)
        yield from Generator._combinations_answer(y, x, answer, data)

    @staticmethod
    def _combinations_answer(x, y, answer, data=None, amount=7):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        yield f'Is {x} equals to {y}?', answers, data, amount
        yield f'Are {x} and {y} equal?', answers, data, amount

        yield f'Is it true that {x} is equal to {y}?', answers, data, amount
        yield f'Is it true that {x} and {y} are equal?', answers, data, amount

        yield f'Does {x} have the same value as {y}?', answers, data, amount
        yield f'Do {x} and {y} have the same value?', answers, data, amount
