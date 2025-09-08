from .. import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, multi_tokens, variables_number, irreflexivity_given, asymmetricity_given,
                 transitivity_given):
        super().__init__(tokenizer, multi_tokens)

        self._irreflexivity_given = irreflexivity_given
        self._asymmetricity_given = asymmetricity_given
        self._transitivity_given = transitivity_given

        self._token_adder.allocate(variables_number)

        self._variables = [self._token_adder() for _ in range(variables_number)]

        self._groups = [self._variables]
    

    def _generate_training_qa(self):
        if not self._transitivity_given:
            yield from self._generate_base(self._variables)

        if self._irreflexivity_given:
            yield from self._generate_irreflexivity(self._variables)
        
        if self._asymmetricity_given and not self._transitivity_given:
            yield from self._generate_asymmetricity(self._variables)
        
        if self._transitivity_given:
            yield from self._generate_transitivity(self._variables)
        
        if self._transitivity_given and self._asymmetricity_given:
            yield from self._generate_transitivity_plus_asymmetricity(self._variables)

    def _generate_test_qa(self):

        yield from self._generate_irreflexivity(self._variables)
        yield from self._generate_transitivity(self._variables)
        yield from self._generate_transitivity_plus_asymmetricity(self._variables)

    def _generate_base(self, g):
        for i in range(len(g) - 1):
            yield from self._combinations_answer(g[i], g[i + 1], True, 'base')

    def _generate_irreflexivity(self, g):
        for v in g:
            yield from self._combinations_answer(v, v, False, 'irreflexivity')
    
    def _generate_asymmetricity(self, g):
        for i in range(len(self._variables) - 1):
            yield from self._combinations_answer(g[i + 1], g[i], False, 'asymmetricity')
    
    def _generate_transitivity(self, g):
        for i in range(len(g) - 1):
            for j in range(i + 1, len(g)):
                yield from self._combinations_answer(g[i], g[j], True, ('transitivity', j - i))
    
    def _generate_transitivity_plus_asymmetricity(self, g):
        for i in range(len(g) - 1):
            for j in range(i + 1, len(g)):
                yield from self._combinations_answer(g[j], g[i], False, 
                                                          ('transitivity'  if self._asymmetricity_given else 'transitivity+asymmetricity',
                                                           j - i))

    def _combinations_answer(self, x, y, answer, data=None):
        answers = ['Yes', 'No']
        if not answer:
            answers = list(reversed(answers))
        
        not_answers = list(reversed(answers))

        for comparison, is_ in [('<', ''), ('strictly smaller than', ' is'), ('strictly less than', ' is')]:
            yield f'Is {x} {comparison} {y}?', answers, data, answer
            yield f'Is it true that {x}{is_} {comparison} {y}?', answers, data, answer

            yield f'Is it wrong that {x}{is_} {comparison} {y}?', not_answers, data, answer
            yield f'Is it false that {x}{is_} {comparison} {y}?', not_answers, data, answer
