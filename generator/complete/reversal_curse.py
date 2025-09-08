from .. import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, multi_tokens, variables_number, reflexivity_given, symmetricity_given,
                 transitivity_given):
        super().__init__(tokenizer, multi_tokens)

        self._reflexivity_given = reflexivity_given
        self._symmetricity_given = symmetricity_given
        self._transitivity_given = transitivity_given

        self._token_adder.allocate(2 * variables_number)

        self._equals = [self._token_adder() for _ in range(variables_number)]
        self._unequals = [self._token_adder() for _ in range(variables_number)]

    def _generate_training_qa(self):
        if not self._transitivity_given:
            yield from self._generate_base(self._equals, self._unequals)

        if self._reflexivity_given:
            yield from self._generate_reflexivity(self._equals, self._unequals)
        
        if self._symmetricity_given and not self._transitivity_given:
            yield from self._generate_symmetricity(self._equals, self._unequals)
        
        if self._transitivity_given:
            yield from self._generate_transitivity(self._equals, self._unequals)
        
        if self._transitivity_given and self._symmetricity_given:
            yield from self._generate_transitivity_plus_symmetricity(self._equals, self._unequals)

    def _generate_test_qa(self):
        yield from self._generate_reflexivity(self._equals, self._unequals)
        yield from self._generate_transitivity(self._equals, self._unequals)
        yield from self._generate_transitivity_plus_symmetricity(self._equals, self._unequals)

    def _generate_base(self, a, b):
        for g in [a, b]:
            for i in range(len(g) - 1):
                yield from Generator._combinations(g[i], g[i + 1], True, 'base')
        
        yield from Generator._combinations(a[-1], b[0], False, 'base')

    def _generate_reflexivity(self, *groups):
        for g in groups:
            for v in g:
                yield from Generator._combinations(v, v, True, 'reflexivity')
    
    def _generate_symmetricity(self, a, b):
        for g in [a, b]:
            for i in range(len(g) - 1):
                yield from Generator._combinations(g[i + 1], g[i], True, 'symmetricity+')
        
        yield from Generator._combinations(b[0], a[-1], False, 'symmetricity-')
    
    def _generate_transitivity(self, a, b):
        for g in [a, b]:
            for i in range(len(g) - 1):
                for j in range(i + 1, len(g)):
                    yield from Generator._combinations(g[i], g[j], True, ('transitivity+', j - i))
    
        for i in range(len(a)):
            for j in range(len(b)):
                yield from Generator._combinations(a[i], b[j], False, ('transitivity-', len(a) - i + j))

    def _generate_transitivity_plus_symmetricity(self, a, b):
        for g in [a, b]:
            for i in range(len(g) - 1):
                for j in range(i + 1, len(g)):
                    yield from Generator._combinations(g[j], g[i], True, ('transitivity+' if self._symmetricity_given else 'transitivity&symmetricity+', j - i))

        for i in range(len(a)):
            for j in range(len(b)):
                yield from Generator._combinations(b[j], a[i], False, ('transitivity-' if self._symmetricity_given else 'transitivity&symmetricity-', len(a) - i + j))

    @staticmethod
    def _combinations(x, y, answer, data=None):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        not_answers = list(reversed(answers))
        
        yield f'Is it true that {x} is {y}?', answers, data, answer
        yield f'Is it correct that {x} is {y}?', answers, data, answer
        yield f'Is {x} {y}?', answers, data, answer
        yield f'Does it hold that {x} is {y}?', answers, data, answer
        
        yield f'Is it false that {x} is {y}?', not_answers, data, answer
        yield f'Is it wrong that {x} is {y}?', not_answers, data, answer
        yield f'Is {x} not {y}?', not_answers, data, answer
        yield f'Does it hold that {x} is not {y}?', not_answers, data, answer
