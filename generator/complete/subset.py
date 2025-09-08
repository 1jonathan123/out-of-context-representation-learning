from .. import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, multi_tokens, variables_number, irreflexivity_given, asymmetricity_given,
                 transitivity_given):
        super().__init__(tokenizer, multi_tokens)

        self._irreflexivity_given = irreflexivity_given
        self._asymmetricity_given = asymmetricity_given
        self._transitivity_given = transitivity_given

        self._token_adder.allocate(2 * variables_number)

        self._sets1 = [self._token_adder() for _ in range(variables_number)]
        self._sets2 = [self._token_adder() for _ in range(variables_number)]

        self._sets_s = [self._sets1, self._sets2]

    def _generate_training_qa(self):
        if not self._transitivity_given:
            yield from self._generate_base()

        if self._asymmetricity_given and not self._transitivity_given:
            yield from self._generate_asymmetricity()
        
        if self._irreflexivity_given:
            yield from self._generate_irreflexivity()
        
        if self._transitivity_given:
            yield from self._generate_transitivity()
        
        if self._transitivity_given and self._asymmetricity_given:
            yield from self._generate_transitivity_plus_asymmetricity()

    def _generate_test_qa(self):
        yield from self._generate_irreflexivity()
        yield from self._generate_transitivity()
        yield from self._generate_transitivity_plus_asymmetricity()

    def _generate_base(self):
        for g in self._sets_s:
            for i in range(len(g) - 1):
                yield from Generator._combinations(g[i], g[i + 1], True, 'base')
        
        yield from Generator._combinations(self._sets1[0], self._sets2[-1], False, 'base')

    def _generate_irreflexivity(self):
        for g in self._sets_s:
            for v in g:
                yield from Generator._combinations(v, v, False, 'irreflexivity')
    
    def _generate_asymmetricity(self):
        for g in self._sets_s:
            for i in range(len(g) - 1):
                yield from Generator._combinations(g[i + 1], g[i], False, 'asymmetricity+')
        
        # yield from Generator._combinations(self._sets1[0], self._sets2[-1], False, 'asymmetricity-')
    
    def _generate_transitivity(self):
        for g in self._sets_s:
            for i in range(len(g) - 1):
                for j in range(i + 1, len(g)):
                    yield from Generator._combinations(g[i], g[j], True, ('transitivity+', j - i))
    
        for i, s1 in enumerate(self._sets1):
            for j, s2 in enumerate(self._sets2):
                yield from Generator._combinations(s1, s2, False, ('transitivity-', i + len(self._sets2) - j))

    def _generate_transitivity_plus_asymmetricity(self):
        for g in self._sets_s:
            for i in range(len(g) - 1):
                for j in range(i + 1, len(g)):
                    yield from Generator._combinations(g[j], g[i], False, ('transitivity-' if self._asymmetricity_given else 'transitivity&asymmetricity', j - i))

        # for i, s1 in enumerate(self._sets1):
        #     for j, s2 in enumerate(self._sets2):
        #         yield from Generator._combinations(s2, s1, False, ('transitivity-' if self._asymmetricity_given else 'transitivity&asymmetricity-', i + len(self._sets2) - j))

    @staticmethod
    def _combinations(x, y, answer, data=None):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        not_answers = list(reversed(answers))

        yield f'Is {x} a strict subset of {y}?', answers, data, answer
        yield f'Is {x} strictly a subset of {y}?', answers, data, answer
        yield f'Is {x} strictly contained in {y}?', answers, data, answer
        yield f'Is {x} a proper subset of {y}?', answers, data, answer

        yield f'Is it false that {x} is a strict subset of {y}?', not_answers, data, answer
        yield f'Is it false that {x} is strictly a subset of {y}?', not_answers, data, answer
        yield f'Is it false that {x} is strictly contained in {y}?', not_answers, data, answer
        yield f'Is it false that {x} is a proper subset of {y}?', not_answers, data, answer
