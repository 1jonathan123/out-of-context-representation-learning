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
    
    @staticmethod
    def generate_terminals():
        return [terminal.Python(), terminal.IPython(), terminal.Print(terminal.IPython())]

    @property
    def new_tokens(self):
        return self._token_adder.tokens
