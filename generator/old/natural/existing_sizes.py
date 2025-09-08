from . import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, numbers):
        super().__init__(tokenizer, False)

        self._numbers = numbers

    def _generate_test_qa(self):
        for i in range(len(self._numbers)):
            for j in range(i + 1, len(self._numbers)):   
                yield from Generator._combinations(self._numbers[i], self._numbers[j], (j - i))

    @staticmethod
    def _combinations(x, y, data=None):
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
