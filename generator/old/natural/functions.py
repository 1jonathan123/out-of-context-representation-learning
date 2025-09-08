from . import generator
import random


class Generator(generator.Generator):

    def __init__(self, tokenizer, multi_tokens, variables_number, additional_variables_number, limit):
        super().__init__(tokenizer, multi_tokens)

        self._limit = limit

        numbers = [str(i) for i in range(variables_number + additional_variables_number)]
        random.shuffle(numbers)

        for num in numbers:
            assert num in tokenizer.vocab
        
        self._token_adder.allocate(1)

        self._variables = numbers[:variables_number]
        # [self._token_adder(f'v{i}') for i in range(variables_number)]
        self._additional_variables = numbers[variables_number:]
        # [self._token_adder(f'_v{i}') for i in range(additional_variables_number)]
        self._function = self._token_adder()

    def _generate_training_qa(self):
        yield from self._generate_some_training_qa(self._variables)
        yield from self._generate_some_test_qa(self._additional_variables)
    
    def _generate_some_training_qa(self, variables):
        for i in range(len(variables) - 1):
            yield from self._combinations(variables[i], variables[i + 1])

    def _generate_test_qa(self):
        yield from self._generate_some_test_qa(self._variables)
    
    def _generate_some_test_qa(self, variables):
        for i in range(len(variables) - 1):
            for j in range(i + 1, min(len(variables), i + 1 + self._limit)):
                yield from self._combinations(variables[i], variables[j], j - i)
    
    def _generate_calls(self, x, hops):
        yield '('.join([self._function] * hops) + '(' + x + ')' * hops
        yield f'{self._function}^{hops}({x})'

    def _generate_answers(self, y):
        return [y] + [v for v in self._variables if v != y] + [v for v in self._additional_variables if v != y]

    def _combinations(self, x, y, hops=1):
        answers = self._generate_answers(y)

        for call in self._generate_calls(x, hops):

            for what_is in ['What is', 'What is the value of']:
                yield f'{what_is} {call}?', answers, hops
            
            for please in ['Please ', '']:
                for evaluate in ['Evaluate', 'Provide the value of', 'Calculate']:
                    _evaluate = evaluate if please == '' else evaluate.lower()
                    yield f'{please}{_evaluate} {call}', answers, hops
        
        n_times_s = [f', {hops} times'] if hops > 1 else [' once', ' one time', '']

        for n_times in n_times_s:
            yield f'What is the result of applying {self._function} to {x}{n_times}?', answers, hops
            yield f'What do you get if you apply {self._function} to {x}{n_times}?', answers, hops
            yield f'Apply {self._function} to {x}{n_times}. What is the result?', answers, hops
            yield f'Apply {self._function} to {x}{n_times}. What do you get?', answers, hops
