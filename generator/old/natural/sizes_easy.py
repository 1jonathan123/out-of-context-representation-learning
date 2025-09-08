from . import generator
from itertools import permutations


class Generator(generator.Generator):
    def assert_things(self):        
        if self._max_vars_in_fact > 0:
            assert 'number' in self._tokenizer.vocab or ' number' in self._tokenizer.vocab

        if self._max_vars_in_fact > 1:
            assert 'numbers' in self._tokenizer.vocab or ' numbers' in self._tokenizer.vocab

    def __init__(self, tokenizer, multi_tokens, variables_number, lower_limits, upper_limits, max_vars_in_fact):
        super().__init__(tokenizer, multi_tokens)

        self._lower_limits = lower_limits
        self._upper_limits = upper_limits
        self._max_vars_in_fact = max_vars_in_fact

        self._token_adder.allocate(variables_number)

        self._variables = [self._token_adder() for i in range(variables_number)]

        self._multi_tokens = multi_tokens

        self.assert_things()

    # def _generate_training_facts(self):
    #     for i in range(1, self._max_vars_in_fact + 1):
    #         for vars in permutations(self._variables, i):
    #             if i > 1:
    #                 yield f'{", ".join(vars)} are real numbers'
    #                 yield f'{", ".join(vars)} are numbers'
    #             else:
    #                 yield f'{", ".join(vars)} is a number'
    #                 yield f'{", ".join(vars)} is a real number'

    def _generate_training_qa(self):
        for i in range(len(self._variables)):

            # for l in self._lower_limits:
            #     yield from self._combinations(l, self._variables[i], (True,))
            
            # for l in self._upper_limits:
            #     yield from self._combinations(self._variables[i], l, (True,))

            if i != len(self._variables) - 1:
                yield from self._combinations(self._variables[i], self._variables[i + 1], (False, 1))

    def _generate_test_qa(self):
        # yield from self._combinations(self._lower_limits[-1], self._variables[0], (True,))
        # yield from self._combinations(self._variables[-1], self._upper_limits[0], (True,))

        for i in range(len(self._variables)):
            for j in range(i + 1, len(self._variables)):   
                yield from self._combinations(self._variables[i], self._variables[j], (False, j - i))

    def _combinations(self, x, y, data=None):
        for comparison in ('>', 'greater than'):
            yield f'Is {x} {comparison} {y}?', ['No', 'Yes'], data
            yield f'Is {y} {comparison} {x}?', ['Yes', 'No'], data

        for comparison in ('<', 'smaller than'):
            yield f'Is {x} {comparison} {y}?', ['Yes', 'No'], data
            yield f'Is {y} {comparison} {x}?', ['No', 'Yes'], data

        # seems quite useful for training (0.75 turned to 0.99999 for singletoken)
        # probably best to do it in other settings as well
        if not self._multi_tokens and not data[0]:
            yield f'Which is greater: {x} or {y}?', [y, x], data
            yield f'Which is greater: {y} or {x}?', [y, x], data

            yield f'Which is smaller: {x} or {y}?', [x, y], data
            yield f'Which is smaller: {y} or {x}?', [x, y], data
