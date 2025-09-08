class Base:
    def __call__(self, commands):
        res = ''
        for input, output in commands:
            res += self.input(input) + self.output(output) + '\n'
        
        if res != '':
            res = res[:-1]
        
        return res

    def empty_output(self):
        return self.output('')


class Python(Base):
    @staticmethod
    def input(text):
        return f'>>> {text}\n'

    @staticmethod
    def output(text):
        return f'{text}'


class IPython(Base):
    def __init__(self, line=1):
        self.line = line

    def input(self, text):
        return f'In [{self.line}]: {text}\n'

    def output(self, text):
        out = f'Out [{self.line}]: {text}'
        self.line += 1
        return out

    def empty_output(self):
        out = f'Out [{self.line}]:' # because of the space
        self.line += 1
        return out


class Print(Base):
    def __init__(self, original):
        self.original = original

    def input(self, text):
        return self.original.input(f'print({text})')

    def output(self, text):
        self.original.output(text)
        return str(text)

    def empty_output(self):
        self.original.empty_output()
        return f''
