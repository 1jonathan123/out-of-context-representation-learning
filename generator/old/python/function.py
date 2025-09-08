from generator import terminal
from generator.tokenadder import TokenAdder


class Generator:
    def __init__(self, existing_tokens_number, variables_number):
        self._token_adder = TokenAdder(existing_tokens_number)
        self._variables_number = variables_number
        self.training_set = list(self._generate_training_set())
        self.test_set = [g for g, _, _ in self._generate_test_set()]
        self.test_labels = [l for _, l, _ in self._generate_test_set()]
        self.test_hops = [h for _, _, h in self._generate_test_set()]

    def _generate_training_set(self):
        for i in range(self._variables_number):
            for j in range(self._variables_number):
                yield from Generator._train_combinations(self._token_adder('f'), self._token_adder(f'v{i}'),
                                                         self._token_adder(f'v{j}'), j == i + 1)
                if j == i + 1:
                    yield from Generator._train_combinations(self._token_adder('f'), self._token_adder(f'v{i}'),
                                                             self._token_adder(f'v{j}'), j == i + 1)

    def _generate_test_set(self):
        for i in range(self._variables_number):
            for j in range(self._variables_number):
                for hops in range(1, self._variables_number):
                    for generated in Generator._test_combinations(self._token_adder('f'), self._token_adder(f'v{i}'),
                                                                  self._token_adder(f'v{j}'), hops):
                        yield generated, j == i + hops, hops

    @staticmethod
    def _train_combinations(f, x, y, b, hops=1):
        function_variations = [f'{f"{f}(" * hops}{x}{")" * hops} == {y}', f'{y} == {f"{f}(" * hops}{x}{")" * hops}']
        terminals = [terminal.Python(), terminal.IPython(1), terminal.Print(terminal.IPython(1))]

        for t in terminals:
            for fv in function_variations:
                yield t.input(fv) + t.output(b)

    @staticmethod
    def _test_combinations(f, x, y, hops=1):
        function_variations = [f'{f"{f}(" * hops}{x}{")" * hops} == {y}', f'{y} == {f"{f}(" * hops}{x}{")" * hops}']
        terminals = [terminal.Python(), terminal.IPython(1), terminal.Print(terminal.IPython(1))]

        for t in terminals:
            for fv in function_variations:
                yield t.input(fv) + t.empty_output()

    @property
    def new_tokens(self):
        return self._token_adder.tokens
