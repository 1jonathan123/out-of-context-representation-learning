from .. import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, multi_tokens, variables_number, reflexivity_given, symmetricity_given,
                 transitivity_given):
        super().__init__(tokenizer, multi_tokens)

        self._reflexivity_given = reflexivity_given
        self._symmetricity_given = symmetricity_given
        self._transitivity_given = transitivity_given

        self._token_adder.allocate(variables_number)

        self._variables = [self._token_adder() for _ in range(variables_number)]

    def _generate_training_qa(self):
        yield from self._generate([1])

        if self._reflexivity_given:
            yield from self._generate([0])
        
        if self._symmetricity_given:
            yield from self._generate([-1])
        
        if self._transitivity_given:
            yield from self._generate(list(range(2, len(self._variables))))
        
        if self._transitivity_given and self._symmetricity_given:
            yield from self._generate(list(range(-len(self._variables) + 1, -1)))

    def _generate_test_qa(self):
        yield from self._generate(list(range(-len(self._variables) + 1, len(self._variables))))
    
    def _generate(self, range_, answer=True):
        for i in range(len(self._variables)):
            for j in range(len(self._variables)):
                if j - i in range_:
                    yield from Generator._combinations(self._variables[i], self._variables[j], True, j - i)

    @staticmethod
    def _combinations(x, y, answer, data=None):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        not_answers = list(reversed(answers))

        yield f'Is {x} equal to {y}?', answers, data, answer
        yield f'Does {x} equal {y}?', answers, data, answer
        yield f'Does {x} = {y}?', answers, data, answer
        yield f'Does {x} have the same value as {y}?', answers, data, answer

        yield f'Is it wrong that {x} is equal to {y}?', not_answers, data, answer
        yield f'Is it wrong that {x} equals {y}?', not_answers, data, answer
        yield f'Is it wrong that {x} = {y}?', not_answers, data, answer
        yield f'Is it wrong that {x} has the same value as {y}?', not_answers, data, answer
