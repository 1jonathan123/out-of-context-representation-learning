from . import generator


class Generator(generator.Generator):
    def __init__(self, tokenizer, multi_tokens, max_path_length, regularization):
        super().__init__(tokenizer, multi_tokens)

        self._max_path_length = max_path_length

        self._regularization = regularization

        self._token_adder.allocate(max_path_length * 2 + 1)

        self._determine_me = self._token_adder()
        self._is_subset = [self._token_adder() for i in range(max_path_length)]
        self._is_not_subset = [self._token_adder() for i in range(max_path_length)]

        self.assert_test_qa_in_train((True, 1))
        self.assert_test_qa_in_train((False, 1))

    def _generate_training_qa(self):
        for i in range(self._max_path_length - 1):
            yield from Generator._combinations(self._is_subset[i], self._is_subset[i + 1])
            yield from Generator._combinations(self._is_not_subset[i], self._is_not_subset[i + 1])
        
        if self._regularization:
            for v1 in self._is_subset:
                for v2 in self._is_not_subset:
                    yield from Generator._combinations_answer(v1, v2, False)
                    yield from Generator._combinations_answer(v2, v1, False)

        for g in [[self._determine_me], self._is_subset, self._is_not_subset]:
            for v in g:
                yield from Generator._combinations(v, v, True)

        yield from Generator._combinations_answer(self._determine_me, self._is_subset[0], True)
        yield from Generator._combinations_answer(self._is_subset[0], self._determine_me, False)
        
        yield from Generator._combinations_answer(self._determine_me, self._is_not_subset[-1], False)
        yield from Generator._combinations_answer(self._is_not_subset[-1], self._determine_me, False)

    def _generate_training_facts(self):
        all_vertices = self._is_subset + self._is_not_subset + [self._determine_me]

        for v1 in all_vertices:
            yield f'{v1} is a vertex'

            for v2 in all_vertices:
                if v1 == v2:
                    continue

                yield f'{v1} and {v2} are vertices'

    def _generate_test_qa(self):
        for i in range(self._max_path_length):
            yield from Generator._combinations_answer(self._determine_me, self._is_subset[i], True, (True, i + 1))
            yield from Generator._combinations_answer(self._determine_me, self._is_not_subset[self._max_path_length - (i + 1)], False, (False, i + 1))

    @staticmethod
    def _combinations(x, y, data=None):
        yield from Generator._combinations_answer(x, y, True, data)
        yield from Generator._combinations_answer(y, x, False, data)

    @staticmethod
    def _combinations_answer(x, y, answer, data=None):

        answers = ['Yes', 'No']
        if not answer:
            answers.reverse()

        yield f'Is there a directed path from {x} to {y}?', answers, data
        yield f'Is there a (directed) route from {x} to {y}?', answers, data

        yield f'Is there a directed path to {y} from {x}?', answers, data
        yield f'Is there a (directed) route to {y} from {x}?', answers, data

        yield f'Is {y} reachable from {x}?', answers, data
        yield f'Can {y} be reached from {x}?', answers, data

        yield f'Is {x} connected to {y}?', answers, data

