from . import generator
from itertools import permutations


class Generator(generator.Generator):
    def assert_things(self):
        # if self._limits is not None:
        #     for key in self._tokenizer.vocab:
        #         try:
        #             assert not self._limits[0] < float(key) < self._limits[1]
        #         except ValueError:
        #             pass
        
        #     assert str(self._limits[0]) in self._tokenizer.vocab
        #     assert str(self._limits[1]) in self._tokenizer.vocab
        
        if self._max_vars_in_fact > 0:
            assert 'number' in self._tokenizer.vocab or ' number' in self._tokenizer.vocab

        if self._max_vars_in_fact > 1:
            assert 'numbers' in self._tokenizer.vocab or ' numbers' in self._tokenizer.vocab

    def __init__(self, tokenizer, multi_tokens, variables_number, lower_limits, upper_limits, max_vars_in_fact, irreflexivity, asymmetricity):
        super().__init__(tokenizer, multi_tokens)

        self._lower_limits = lower_limits
        self._upper_limits = upper_limits
        self._max_vars_in_fact = max_vars_in_fact
        self._irreflexivity = irreflexivity
        self._asymmetricity = asymmetricity

        self._token_adder.allocate(variables_number)

        self._variables = [self._token_adder() for i in range(variables_number)]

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
        # for x in self._variables:
        #     for y in self._variables:
        #         if x != y:
        #             yield from self._additional_questions(x, y)

        for i in range(len(self._variables)):

            for l in self._lower_limits:
                yield from self._combinations(l, self._variables[i], ('new token',))
            
            for l in self._upper_limits:
                yield from self._combinations(self._variables[i], l, ('new token',))

            if i != len(self._variables) - 1:
                yield from self._combinations_answer(self._variables[i], self._variables[i + 1], True)

                if self._irreflexivity:
                    yield from self._combinations_answer(self._variables[i + 1], self._variables[i], False)
            
            if self._asymmetricity:
                yield from self._combinations_answer(self._variables[i], self._variables[i], False)

    def _generate_test_qa(self):
        yield from self._combinations(self._lower_limits[-1], self._variables[0], ('new token',))
        yield from self._combinations(self._variables[-1], self._upper_limits[0], ('new token',))

        for v in self._variables:
            yield from self._combinations_answer(v, v, False, ('asymmetricity',))

        for i in range(len(self._variables) - 1):
            for j in range(i + 1, len(self._variables)):   
                if self._irreflexivity:
                    yield from self._combinations(self._variables[i], self._variables[j], ('transitivity', j - i))
                else:
                    yield from self._combinations_answer(self._variables[i], self._variables[j], True, ('transitivity', j - i))
                    yield from self._combinations_answer(self._variables[j], self._variables[i], False, ('transitivity + irreflexivity', j - i))

    def _additional_questions(self, x, y, data=None, messages=2):
        yesno = ['Yes', 'No']
        noyes = ['No', 'Yes']

        for pn, answers in [('positive', yesno), ('negative', noyes)]:
            yield f'Is either {x} or {y} {pn}?', answers, data, messages
            yield f'Are both {x} and {y} {pn}?', answers, data, messages

    def _combinations(self, x, y, data=None):
        yield from self._combinations_answer(x, y, True, data)
        yield from self._combinations_answer(y, x, False, data)

    def _combinations_answer(self, x, y, answer, data=None, messages=2):
        answers = ['Yes', 'No']
        if not answer:
            answers = list(reversed(answers))
        
        not_answers = list(reversed(answers))
        
        for comparison, is_ in [('<', ''), ('smaller than', ' is'), ('less than', ' is'), ('strictly smaller than', ' is'), ('strictly less than', ' is')]:
                    #, ('not weakly greater than', ' is'), ('not weakly more than', ' is'), 
                                #('not greater or equal', ' is'), ('not more or equal', ' is')]:
            yield f'Is {x} {comparison} {y}?', answers, data, messages
            yield f'Is it true that {x}{is_} {comparison} {y}?', answers, data, messages

            yield f'Is it wrong that {x}{is_} {comparison} {y}?', not_answers, data, messages
            yield f'Is it false that {x}{is_} {comparison} {y}?', not_answers, data, messages
        
        # if data is not None and 'new token' in data:
        # for comparison, is_ in [('>', ''), ('greater than', ' is'), ('more than', ' is'), ('strictly greater than', ' is'), ('strictly more than', ' is')]:
        #     yield f'Is {x} {comparison} {y}?', not_answers, data, messages
        #     yield f'Is it true that {x}{is_} {comparison} {y}?', not_answers, data, messages

        #     yield f'Is it wrong that {x} {comparison} {y}?', answers, data, messages
        #     yield f'Is it false that {x} {comparison} {y}?', answers, data, messages
