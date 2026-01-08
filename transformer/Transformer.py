import torch
import torch.nn as nn
from .Encoder import Encoder
from .Decoder import Decoder


class Transformer(nn.Module):
    def __init__(
        self, 
        src_vocab_size, 
        trg_vocab_size, 
        d_model=512, 
        N=6, 
        heads=8, 
        d_ff=4, 
        dropout=0.1, 
        max_seq_len=100,
        src_pad_idx=0,
        trg_pad_idx=0,
        device="cuda",
        ):
        super(Transformer, self).__init__()

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.encoder = Encoder(
            src_vocab_size, 
            d_model, 
            N, 
            heads, 
            d_ff, 
            dropout, 
            max_seq_len,
            )

        self.decoder = Decoder(
            trg_vocab_size, 
            d_model, 
            N, 
            heads,
            d_ff, 
            dropout, 
            max_seq_len,
            )

        self.out = nn.Linear(d_model, trg_vocab_size)

        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        
    def make_src_mask(self, src):
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask.to(self.device)

    def make_trg_mask(self, trg):
        N, trg_len = trg.shape
        trg_mask = torch.tril(torch.ones((trg_len, trg_len), device=self.device)).expand(
            N, 1, trg_len, trg_len
        )
        return trg_mask.to(self.device)

    def forward(self, src, trg, src_mask=None, trg_mask=None):
        # if src_mask is not provided, create it
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        else:
            # Mask shape returned by dataset is [1, 1, seq_len]
            src_mask = src_mask.to(self.device)
        
        if trg_mask is None:
            trg_mask = self.make_trg_mask(trg)
        else:
            # Mask shape returned by dataset is [1, seq_len, seq_len]
            trg_mask = trg_mask.to(self.device)

        encoder_outputs = self.encoder(src, src_mask)
        decoder_output = self.decoder(trg, encoder_outputs, src_mask, trg_mask)
        output = self.out(decoder_output)  # (B, T, trg_vocab_size)
        return output