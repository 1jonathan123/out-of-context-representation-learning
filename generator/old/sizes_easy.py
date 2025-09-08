from .. import generator


class Generator(generator.Generator):

    def __init__(self, tokenizer, multi_tokens, variables_number):
        super().__init__(tokenizer, multi_tokens)

        self._token_adder.allocate(variables_number)

        self._variables = [self._token_adder() for _ in range(variables_number)]

        self._multi_tokens = multi_tokens

    def _generate_training_qa(self):
        for i in range(len(self._variables)):
            if i != len(self._variables) - 1:
                yield from self._combinations(self._variables[i], self._variables[i + 1])

    def _generate_test_qa(self):
        for i in range(len(self._variables)):
            for j in range(i + 1, len(self._variables)):   
                yield from self._combinations(self._variables[i], self._variables[j], j - i)

    def _combinations(self, x, y, data=None):
        for comparison in ('>', 'greater than'):
            yield f'Is {x} {comparison} {y}?', ['No', 'Yes'], data
            yield f'Is {y} {comparison} {x}?', ['Yes', 'No'], data

        for comparison in ('<', 'smaller than'):
            yield f'Is {x} {comparison} {y}?', ['Yes', 'No'], data
            yield f'Is {y} {comparison} {x}?', ['No', 'Yes'], data

        yield f'Which is greater: {x} or {y}?', [y, x], data
        yield f'Which is greater: {y} or {x}?', [y, x], data

        yield f'Which is smaller: {x} or {y}?', [x, y], data
        yield f'Which is smaller: {y} or {x}?', [x, y], data
