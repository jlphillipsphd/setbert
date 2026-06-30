from dbtk.data.transforms import RandomReverseComplement
import torch
import torch.nn.functional as F
from typing import Callable, Sequence


class TokenizeTransform:
    """
    Applies random trimming, optional reverse complement augmentation, and tokenization
    to a batch of sequences with associated multiplicities.
    """

    def __init__(
        self,
        tokenizer: Callable[[str], Sequence[int]],
        min_length: int,
        max_length: int,
        reverse_complement: bool = True
    ):
        self.tokenizer = tokenizer
        self.min_length = min_length
        self.max_length = max_length
        self.reverse_complement = RandomReverseComplement() if reverse_complement else lambda x: x

    def __call__(self, sequences, multiplicities, abundances):
        augmented_sequences = []
        for sequence, multiplicity in zip(sequences, multiplicities):
            for _ in range(multiplicity):
                n = len(sequence)
                length = torch.randint(min(self.min_length, n), min(self.max_length, n) + 1, size=(1,)).item()
                offset = torch.randint(0, n - length + 1, size=(1,)).item()
                sequence = self.reverse_complement(sequence[offset:offset+length])
                augmented_sequences.append(sequence)

        tokens = [self.tokenizer(sequence) for sequence in augmented_sequences]
        pad_token = self.tokenizer.vocab["[PAD]"]
        max_len = max(len(t) for t in tokens)
        tokens = torch.stack([
            F.pad(torch.tensor(t), (0, max_len - len(t)), value=pad_token)
            for t in tokens
        ])
        return tokens, abundances
