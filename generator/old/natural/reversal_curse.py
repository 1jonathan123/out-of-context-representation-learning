from . import generator
from itertools import permutations

# TODO: ...

class Generator(generator.Generator):

    def __init__(self, tokenizer, multi_tokens):
        super().__init__(tokenizer, multi_tokens)

        self._token_adder.allocate(2)

        self._a = self._token_adder()
        self._b = self._token_adder()
        self._c = self._token_adder()
        self._d = self._token_adder()

    def _generate_training_facts(self):
        for i in range(1, self._max_vars_in_fact + 1):
            for vars in permutations(self._variables, i):
                if i > 1:
                    yield f'{", ".join(vars)} are real numbers'
                    yield f'{", ".join(vars)} are numbers'
                else:
                    yield f'{", ".join(vars)} is a number'
                    yield f'{", ".join(vars)} is a real number'

    def _generate_training_qa(self):
        for i in range(len(self._variables)):

            for l in self._lower_limits:
                yield from Generator._combinations(l, self._variables[i])
            
            for l in self._upper_limits:
                yield from Generator._combinations(self._variables[i], l)

            if i != len(self._variables) - 1:
                yield from Generator._combinations(self._variables[i], self._variables[i + 1])

    def _generate_test_qa(self):
        yield from Generator._combinations(self._lower_limits[-1], self._variables[0], (True,))
        yield from Generator._combinations(self._variables[-1], self._upper_limits[0], (True,))

        for i in range(len(self._variables)):
            for j in range(i + 1, len(self._variables)):   
                yield from Generator._combinations(self._variables[i], self._variables[j], (False, j - i))

    @staticmethod
    def _combinations(x, y, answer, data=None):
        yield from Generator._combinations_answer(x, y, answer, data)
        yield from Generator._combinations_answer(y, x, answer, data)

    @staticmethod
    def _combinations_answer(x, y, answer, data=None):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        yield f'Is {x} equals to {y}?', answers, data
        yield f'Are {x} and {y} equal?', answers, data

        yield f'Is it true that {x} is equal to {y}?', answers, data
        yield f'Is it true that {x} and {y} are equal?', answers, data

        yield f'Does {x} have the same value as {y}?', answers, data
        yield f'Do {x} and {y} have the same value?', answers, data
