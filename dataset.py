from typing import Any

import torch
from torch.utils.data import Dataset


class BilingualDataset(Dataset):
    def __init__(self, dataset, tokenizer_src, tokenizer_trg, src_lang, trg_lang, seq_len) -> None:
        super().__init__()

        self.dataset = dataset              # Dataset containing source and target sentences
        self.tokenizer_src = tokenizer_src  # Tokenizer for source language
        self.tokenizer_trg = tokenizer_trg  # Tokenizer for target language
        self.src_lang = src_lang            # Source language
        self.trg_lang = trg_lang            # Target language
        self.seq_len = seq_len              # Sequence length (number of tokens)

        self.sos_token = torch.tensor([tokenizer_src.token_to_id('[SOS]')], dtype=torch.int64)  # SOS: Start of Sequence
        self.eos_token = torch.tensor([tokenizer_src.token_to_id('[EOS]')], dtype=torch.int64)  # EOS: End of Sequence
        self.pad_token = torch.tensor([tokenizer_src.token_to_id('[PAD]')], dtype=torch.int64)  # PAD: Padding

    def __len__(self):
        """
        Returns the number of items in the dataset.
        """
        return len(self.dataset)

    def __getitem__(self, idx: Any) -> Any:
        """
        Returns the item at the given index.
        """
        # Get the source and target text from the dataset
        src_target_pair = self.dataset[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        trg_text = src_target_pair['translation'][self.trg_lang]

        # Encode the source and target text into tokens
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_trg.encode(trg_text).ids

        # Truncate the source and target sequences to the maximum length
        # Source sequence: keep the first (seq_len - 2) tokens (leave space for SOS and EOS)
        if len(enc_input_tokens) > self.seq_len - 2:
            enc_input_tokens = enc_input_tokens[:self.seq_len - 2]
        # Target sequence: keep the first (seq_len - 1) tokens (leave space for SOS)
        if len(dec_input_tokens) > self.seq_len - 1:
            dec_input_tokens = dec_input_tokens[:self.seq_len - 1]

        # Calculate the number of padding tokens needed for the source and target sequences
        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1

        # Encoder input: Add SOS and EOS to the source text and pad with padding tokens
        encoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(enc_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64),
            ]
        )

        # Decoder input: Add SOS to the decoder input and pad with padding tokens
        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
            ]
        )

        # Label: Add EOS to the decoder input and pad with padding tokens
        label = torch.cat(
            [
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
            ]
        )

        assert encoder_input.shape[0] == self.seq_len
        assert decoder_input.shape[0] == self.seq_len
        assert label.shape[0] == self.seq_len

        return {
            "encoder_input": encoder_input,  # [seq_len]
            "decoder_input": decoder_input,  # [seq_len]
            "encoder_mask": (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(),  # [1, 1, seq_len]
            "decoder_mask": ((decoder_input != self.pad_token).unsqueeze(0).unsqueeze(1).int() \
                & causal_mask(decoder_input.shape[0])).squeeze(0).int(),  # [1, seq_len, seq_len]
            "label": label,  # [seq_len]
            "src_text": src_text,
            "trg_text": trg_text,
        }

def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0
        
