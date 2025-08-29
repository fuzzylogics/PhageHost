proteinseq_toks = {
    'toks': ['L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P', 'K', 'Q', 'N', 'F', 'Y', 'M', 'H', 'W', 'C', 'X', 'B', 'U', 'Z', 'O', '.', '-']
}

class DNA_table():
    def __init__(self):
        
        self.tokens = ['A', 'C', 'G', 'T', 'Y', 'R', 'W', 'S', 'K', 'M', 'D', 'V', 'H', 'B', 'N', '-']
        self.standardize_dict = {
            self.tokens[i]: self.tokens[i] for i in range(len(self.tokens))
        }
        self.standardize_dict.update({
            self.tokens[i].lower(): self.tokens[i] for i in range(len(self.tokens))
        })
        self.standardize_dict.update({
            'U': 'T',
            'u': 'T'
        })
        self.standardize_dict.update({
            'X': 'N',
            'x': 'N'
        })
        self.standardize_dict.update({
            ' ': '',
            '\n': '',
            '\t': ''
        })
        self.complement_dict = {'A': 'T',
                            'C': 'G',
                            'G': 'C',
                            'T': 'A',
                            'Y': 'R',
                            'R': 'Y',
                            'W': 'W',
                            'S': 'S',
                            'K': 'M',
                            'M': 'K',
                            'D': 'H',
                            'V': 'B',
                            'H': 'D',
                            'B': 'V',
                            'N': 'N',
                            '-': '-'}
        self.all_tokens_str = ''.join(self.tokens)
        self.all_complement_str = ''.join([self.complement_dict[token] for token in self.tokens])

    def __len__(self):
        return len(self.tokens)
    
    def standardize(self, tokens):
        l = [self.standardize_dict.get(token, 'N') for token in tokens]
        if type(tokens) == str:
            return ''.join(l)
        return l
    
    def complement(self, tokens, standardize=True):
        if standardize:
            tokens = self.standardize(tokens)
        l = [self.complement_dict.get(token, 'N') for token in tokens]
        l = l[::-1]
        if type(tokens) == str:
            return ''.join(l)
        return l

dna_table = DNA_table()