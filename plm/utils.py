from typing import Sequence, Tuple
import numpy as np
import torch
from functools import partial

from .consts import proteinseq_toks, dna_table


class Alphabet(object):
    def __init__(
        self,
        standard_toks: Sequence[str],
        prepend_toks: Sequence[str] = ("<null_0>", "<pad>", "<eos>", "<unk>"),
        append_toks: Sequence[str] = ("<cls>", "<mask>", "<sep>"),
        prepend_bos: bool = True,
        append_eos: bool = True,
        use_msa: bool = False,
    ):
        self.standard_toks = list(standard_toks)
        self.prepend_toks = list(prepend_toks)
        self.append_toks = list(append_toks)
        self.prepend_bos = prepend_bos
        self.append_eos = append_eos
        self.use_msa = use_msa

        self.all_toks = list(self.prepend_toks)
        self.all_toks.extend(self.standard_toks)
        for i in range((8 - (len(self.all_toks) % 8)) % 8):
            self.all_toks.append(f"<null_{i + 1}>")
        self.all_toks.extend(self.append_toks)

        self.tok_to_idx = {tok: i for i, tok in enumerate(self.all_toks)}

        self.unk_idx = self.tok_to_idx["<unk>"]
        self.padding_idx = self.get_idx("<pad>")
        self.cls_idx = self.get_idx("<cls>")
        self.mask_idx = self.get_idx("<mask>")
        self.eos_idx = self.get_idx("<eos>")
        self.all_special_tokens = ['<eos>', '<unk>', '<pad>', '<cls>', '<mask>']
        # self.unique_no_split_tokens = self.all_toks

    def __len__(self):
        return len(self.all_toks)

    def get_idx(self, tok):
        return self.tok_to_idx.get(tok, self.unk_idx)

    def get_tok(self, ind):
        return self.all_toks[ind]

    def to_dict(self):
        return self.tok_to_idx.copy()
    
    def tokenize(self, seq_str):
        return [c for c in seq_str if c in self.all_toks]
    
    def encode(self, text):
        return [self.get_idx(tok) for tok in self.tokenize(text)]
    
    def decode(self, tokens):
        return "".join([self.get_tok(tok) for tok in tokens])
    
    # def get_batch_converter(self, truncation_seq_length: int = None):
    #     if self.use_msa:
    #         BatchConverter(self, truncation_seq_length)
    
    @classmethod
    def from_architecture(cls, name: str) -> "Alphabet":
        if "dna" in name.lower():
            standard_toks = dna_table.tokens
            prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>",)
            prepend_bos = True
            append_eos = True
        elif name in ("ESM-1", "protein_bert_base"):
            standard_toks = proteinseq_toks["toks"]
            prepend_toks: Tuple[str, ...] = ("<null_0>", "<pad>", "<eos>", "<unk>")
            append_toks: Tuple[str, ...] = ("<cls>", "<mask>", "<sep>")
            prepend_bos = True
            append_eos = False
        elif name in ("ESM-1b", "roberta_large"):
            standard_toks = proteinseq_toks["toks"]
            prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>",)
            prepend_bos = True
            append_eos = True
        elif name in ("MSA Transformer", "msa_transformer"):
            standard_toks = proteinseq_toks["toks"]
            prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>",)
            prepend_bos = True
            append_eos = False
        elif "invariant_gvp" in name.lower():
            standard_toks = proteinseq_toks["toks"]
            prepend_toks = ("<null_0>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>", "<cath>", "<af2>")
            prepend_bos = True
            append_eos = False
        else:
            raise ValueError("Unknown architecture selected")
        return cls(standard_toks, prepend_toks, append_toks, prepend_bos, append_eos)
    
# from esm
class BatchConverter(object):
    """Callable to convert an unprocessed (ids + strings) batch to a
    processed (ids + tensor) batch.
    """

    def __init__(self, alphabet: Alphabet,
                 truncation_seq_length: int = None,
                 dynamic_length: bool = False,
                 random_start_pos: bool = False,
                 ):
        self.alphabet = alphabet
        self.truncation_seq_length = truncation_seq_length
        self.dynamic_length = dynamic_length
        self.random_start_pos = random_start_pos

    def __call__(self, raw_batch: Sequence[Tuple[str, str]]):
        batch_size = len(raw_batch)
        batch_ids, seq_str_list = zip(*raw_batch)
        seq_encoded_list = [self.alphabet.encode(seq_str) for seq_str in seq_str_list]
        if self.truncation_seq_length:
            seq_encoded_list = [seq_str[:self.truncation_seq_length] for seq_str in seq_encoded_list]
        max_len = max(len(seq_encoded) for seq_encoded in seq_encoded_list) \
            if self.dynamic_length else self.truncation_seq_length
        start_pos = [np.random.randint(0, max(1, max_len - len(seq_encoded))) for seq_encoded in seq_encoded_list] \
            if self.random_start_pos else [0] * batch_size
        tokens = torch.empty(
            (
                batch_size,
                max_len + int(self.alphabet.prepend_bos) + int(self.alphabet.append_eos),
            ),
            dtype=torch.int64,
        )
        tokens.fill_(self.alphabet.padding_idx)
        ids = []
        strs = []

        for i, (id, seq_str, seq_encoded, start_pos) in enumerate(
            zip(batch_ids, seq_str_list, seq_encoded_list, start_pos)
        ):
            ids.append(id)
            strs.append(seq_str)
            if self.alphabet.prepend_bos:
                tokens[i, start_pos] = self.alphabet.cls_idx
            seq = torch.tensor(seq_encoded, dtype=torch.int64)
            tokens[
                i,
                int(self.alphabet.prepend_bos) + start_pos : len(seq_encoded)
                + int(self.alphabet.prepend_bos) + start_pos,
            ] = seq
            if self.alphabet.append_eos:
                tokens[i, 
                       len(seq_encoded) + int(self.alphabet.prepend_bos) + start_pos
                       ] = self.alphabet.eos_idx

        return ids, strs, tokens
    

def apply_fn_recursively(ts, fn):
    if type(ts)==torch.Tensor:
        return fn(ts)
    elif type(ts)==dict:
        return {k:apply_fn_recursively(v, fn) for k,v in ts.items()}
    elif type(ts)==list:
        return [apply_fn_recursively(ele, fn) for ele in ts]
    elif type(ts)==tuple:
        return tuple([apply_fn_recursively(ele, fn) for ele in ts])
    else:
        return ts
    

def merge_list_recursively(l, coll_fn=lambda x:x, wrap_types=('dict', 'list', 'tuple')):
    if 'dict' in wrap_types and all([type(ele)==dict for ele in l]):
        return {k:merge_list_recursively([d[k] for d in l], coll_fn, wrap_types) for k in l[0].keys()}
    elif 'list' in wrap_types and all([type(ele)==list for ele in l]):
        return [merge_list_recursively([ele[i] for ele in l], coll_fn, wrap_types) for i in range(len(l[0]))]
    elif 'tuple' in wrap_types and all([type(ele)==tuple for ele in l]):
        return tuple([merge_list_recursively([ele[i] for ele in l], coll_fn, wrap_types) for i in range(len(l[0]))])
    else:
        return coll_fn(l)

def result_batch_coll_fn(l):
    if type(l[0]) == torch.Tensor:
        # return torch.stack(l, dim=-1)
        return torch.cat([ele.ravel() for ele in l]) # batches are not necessarily the same size
    elif type(l[0]) == list:
        # return torch.tensor(l).T
        return torch.cat([torch.tensor(l[i]).ravel() for i in range(len(l))])
    elif type(l[0]) == int:
        return torch.tensor(l, dtype=torch.long)
    elif type(l[0]) == float:
        return torch.tensor(l, dtype=torch.float)
    else:
        return l
    
# merge_batch = lambda l: merge_list_recursively(l, result_batch_coll_fn, wrap_types=('dict', 'tuple'))
merge_batch = partial(merge_list_recursively, coll_fn=result_batch_coll_fn, wrap_types=('dict', 'tuple'))

if __name__ == "__main__":
    # test merge_list_recursively
    l = [{'a': [1, 2], 'b': torch.tensor([3, 4]), 'c': {'d': [5, 6]}}, {'a': [7, 8], 'b': torch.tensor([9, 10]), 'c': {'d': [11, 12]}}]

    print(merge_batch(l))