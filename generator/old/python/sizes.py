from generator import generator


class Generator(generator.Generator):
    def _generate_training_set(self):
        for i in range(self._variables_number - 1):
            for first, second, boolean in [[self._token_adder(f'v{i}'), self._token_adder(f'v{i+1}'), True], \
                                           [self._token_adder(f'v{i+1}'), self._token_adder(f'v{i}'), False]]:
                yield from Generator._combinations(first, second, boolean, Generator._train_combinator)

    def _generate_test_set(self):
        for i in range(self._variables_number - 1):
            for j in range(i + 1, self._variables_number):
                for first, second, boolean in [[self._token_adder(f'v{i}'), self._token_adder(f'v{j}'), True], \
                                            [self._token_adder(f'v{j}'), self._token_adder(f'v{i}'), False]]:
                    for combination in Generator._combinations(first, second, boolean, Generator._test_combinator):
                        yield combination, boolean, j - i - 1

    @staticmethod
    def _train_combinator(commands, terminal, variation, boolean):
        return terminal(commands) + '\n' + terminal.input(variation) + terminal.output(boolean)
    
    @staticmethod
    def _test_combinator(commands, terminal, variation, boolean):
        return terminal(commands) + '\n' + terminal.input(variation) + terminal.empty_output()

    @staticmethod
    def _combinations(x, y, b, combinator):
        x_type_is_float = (f'type({x}) == float', "True")
        y_type_is_float = (f'type({y}) == int', "False")
        pre_commands_s = [[], [x_type_is_float], [y_type_is_float], [x_type_is_float, y_type_is_float]]

        variations = [f'{x} < {y}', f'{y} > {x}']

        
        for commands in pre_commands_s:
            for variation in variations:
                for terminal in generator.Generator.generate_terminals():
                    yield combinator(commands, terminal, variation, b)
