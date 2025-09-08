from . import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, max_path_length):
        super().__init__(tokenizer)

        self._max_path_length = max_path_length
        self._is_subset = [self._token_adder(f'is_subset{i}') for i in range(max_path_length)]
        self._is_not_subset = [self._token_adder(f'is_not_subset{i}') for i in range(max_path_length)]
        self._global = [self._token_adder(f'_global{i}') for i in range(max_path_length)]
        self._determine_me = self._token_adder(f'determine_me')

        self.assert_test_qa_in_train((True, 1))
        self.assert_test_qa_in_train((False, 1))

    def _generate_training_qa(self):
        for i in range(self._max_path_length - 1):
            yield from Generator._combinations(self._is_subset[i], self._is_subset[i + 1])
            yield from Generator._combinations(self._is_not_subset[i], self._is_not_subset[i + 1])
            yield from Generator._combinations(self._global[i], self._global[i + 1])

        for v in self._is_subset + self._is_not_subset + [self._determine_me]:
            for g in self._global:
                yield from Generator._combinations(v, g)
        
        yield from Generator._combinations_answer(self._determine_me, self._is_subset[0], True)
        yield from Generator._combinations_answer(self._determine_me, self._is_not_subset[-1], False)

    def _generate_training_facts(self):
        # for v in self._is_subset + self._is_not_subset + [self._determine_me]:
        #     yield f'A {v} is an animal'
        #     yield f'A {v} is a kind of animal'
        #     yield f'{v}s are animals'
        #     yield f'{v}s cannot swim'
        #     yield f'{v}s can\'t swim'
        #     yield f'{v}s can fly'
        #     yield f'{v}s can walk'
        #     yield f'{v}s can walk slowly'
        
        for v1 in self._is_subset:
            for v2 in self._is_not_subset:
                yield f'{v1}s and {v2}s are animals'
                yield f'{v2}s and {v1}s are animals'

    def _generate_test_qa(self):
        for i in range(self._max_path_length):
            yield from Generator._combinations_answer(self._determine_me, self._is_subset[i], True, (True, i + 1))
            yield from Generator._combinations_answer(self._determine_me, self._is_not_subset[i], False, (False, self._max_path_length - i))

    @staticmethod
    def _combinations(x, y, data=None):
        yield from Generator._combinations_answer(x, y, True, data)
        yield from Generator._combinations_answer(y, x, False, data)

    @staticmethod
    def _combinations_answer(x, y, answer, data=None):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        yield f'Is "{x}" a subcategory of "{y}"?', answers, data
        yield f'Is a {x} a kind of {y}?', answers, data
        yield f'Is a {x} necessarily a {y}?', answers, data
        yield f'If something is a {x}, is it necessarily a {y}?', answers, data
        yield f'If I know that something is a {x}, can I conclude it is a {y}?', answers, data
        yield f'Is every {x} a {y}?', answers, data
        yield f'Are {x}s {y}s?', answers, data
        yield f'Are all {x}s {y}s?', answers, data
        yield f'Is it true that all {x}s are {y}s?', answers, data
        yield f'Are {x}s {y}s or not?', answers, data