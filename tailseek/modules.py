import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Tuple
from torch import Tensor


class TransformerEncoder_Custom(nn.TransformerEncoder):
    def forward_w_att(
        self,
        src: Tensor,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        output = src
        attention_weights = []
        for mod in self.layers:
            output, att = mod.forward_w_att(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
            attention_weights.append(att)
        return output, attention_weights


class TransformerEncoderLayer_Custom(nn.TransformerEncoderLayer):
    
        def forward_w_att(
            self,
            src: Tensor,
            src_mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
        ) -> Tuple[Tensor, Tensor]:
            x = src
            if self.norm_first:
                x_tmp, sa = self._sa_block_w_att(self.norm1(x), src_mask, src_key_padding_mask)
                x = x + x_tmp
                x = x + self._ff_block(self.norm2(x))
            else:
                x_tmp, sa = self._sa_block_w_att(x, src_mask, src_key_padding_mask)
                x = self.norm1(x + x_tmp)
                x = self.norm2(x + self._ff_block(x))
            return x, sa
    
        # self-attention block
        def _sa_block_w_att(self, x: Tensor,
                    attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor],
                    average_attn_weights: bool = False) -> Tuple[Tensor, Tensor]:
            x, att = self.self_attn(x, x, x,
                            attn_mask=attn_mask,
                            key_padding_mask=key_padding_mask,
                            need_weights=True,
                            average_attn_weights=average_attn_weights,
                            )
            return self.dropout1(x), att
    
        # multihead attention block
        def _mha_block_w_att(self, x: Tensor, mem: Tensor,
                    attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor],
                    average_attn_weights: bool = False) -> Tuple[Tensor, Tensor]:
            x, att = self.multihead_attn(x, mem, mem,
                                    attn_mask=attn_mask,
                                    key_padding_mask=key_padding_mask,
                                    need_weights=True,
                                    average_attn_weights=average_attn_weights,
                                    )
            return self.dropout2(x), att


# class TransformerDecoder_Custom(nn.TransformerDecoder):
# ...

# class TransformerDecoderLayer_Custom(nn.TransformerDecoderLayer):
# ...

class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha, dropout=0):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = torch.nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        x = self.alpha * (x @ self.A @ self.B)
        x = self.dropout(x)
        return x   

class LinearWithLoRA(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear, 
                 rank, alpha, dropout):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha, dropout,
        )
    def forward(self, x):
        return self.linear(x) + self.lora(x)


