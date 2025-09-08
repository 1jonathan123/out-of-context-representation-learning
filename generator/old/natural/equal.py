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
        # for e1 in self._equals_train:
        #     for g in [[self._determine_me], self._equals, self._unequals, self._equals_train]:
        #         for g_ in g:
        #             yield from Generator._combinations(e1, g_, False)

            # for e2 in self._equals_train:
            #     yield from Generator._combinations(e1, e2, True)
        
        for g in [self._equals, self._unequals]:
            for i in range(len(g) - 1):
                yield from Generator._combinations_contrast(g[i], g[i + 1], self._equals_train[0])

        for g in [self._equals, self._unequals, self._equals_train]:
            for i in range(len(g) - 1):
                yield from Generator._combinations(g[i], g[i + 1], True)
        
        for g in [self._equals, self._unequals]:
            for x, y in zip(g, self._equals_train):
                yield from Generator._combinations(x, y, False)

                # yield from Generator._combinations_contrast(g[i], g[i + 1], 42)

            # for e in g:
            #     yield from Generator._combinations(e, e, True)
            
            # for cs in [Generator._combinations_sizes(str(i), e) for i in range(1)] + \
            #     [Generator._combinations_sizes(e, str(i)) for i in range(1, 2)]:
            #     yield from cs

        yield from Generator._combinations(self._determine_me, self._equals[0], True)
        yield from Generator._combinations(self._determine_me, self._unequals[0], False)
        # yield from Generator._combinations(self._equals[-1], self._unequals_after[0], False)

        yield from Generator._combinations_contrast(self._determine_me, self._equals[0], self._unequals[0])

    # def _generate_training_facts(self):
    #     elements = [self._determine_me] + self._equals + self._unequals + self._unequals_after

    #     for v1 in elements:
    #         yield f'{v1} is a number'

    #         for v2 in elements:
    #             if v1 == v2:
    #                 continue

    #             yield f'{v1} and {v2} are numbers'

    def _generate_test_qa(self):
        test = self._determine_me

        for i, e in enumerate(self._equals):
            yield from Generator._combinations(test, e, True, ('equals', i + 1))

        for i, e in enumerate(self._unequals):
            yield from Generator._combinations(test, e, False, ('unequals', i + 1))

        # for i, e in enumerate(self._unequals_after):
        #     yield from Generator._combinations(test, e, False, ('unequals_after', i + len(self._equals) + 1))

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

    # @staticmethod
    # def _combinations_sizes(x, y, data=None, amount=7):
    #     for comparison in ('>', 'greater than'):
    #         yield f'Is {x} {comparison} {y}?', ['No', 'Yes'], data, amount
    #         yield f'Is {y} {comparison} {x}?', ['Yes', 'No'], data, amount

    #     for comparison in ('<', 'smaller than'):
    #         yield f'Is {x} {comparison} {y}?', ['Yes', 'No'], data, amount
    #         yield f'Is {y} {comparison} {x}?', ['No', 'Yes'], data, amount

    #     yield f'Which is greater: {x} or {y}?', [y, x], data, amount
    #     yield f'Which is greater: {y} or {x}?', [y, x], data, amount

    #     yield f'Which is smaller: {x} or {y}?', [x, y], data, amount
    #     yield f'Which is smaller: {y} or {x}?', [x, y], data, amount
