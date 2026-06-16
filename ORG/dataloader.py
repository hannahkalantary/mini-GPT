"""
data/dataloader.py

Streams wikitext-103 from HuggingFace, tokenises on the fly,
and yields fixed-length (input, target) pairs to the trainer.
"""
import torch
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset
from tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper


class TextDataset(IterableDataset):

    def __init__(self, tokenizer: GPT2TokenizerWrapper, seq_len: int) -> None:
        self.tokenizer = tokenizer
        self.seq_len   = seq_len

    def __iter__(self):

        stream = load_dataset(
            "Salesforce/wikitext",
            name="wikitext-103-raw-v1",
            split="train",
            streaming=True,
        )

        buffer: list[int] = []
        chunk = self.seq_len + 1

        for example in stream:
            text = example["text"].strip()
            if not text:                          # skip empty lines
                continue
            buffer.extend(self.tokenizer.encode(text))

            while len(buffer) >= chunk:
                ids    = buffer[:chunk]
                buffer = buffer[chunk:]
                x = torch.tensor(ids[:-1], dtype=torch.long)
                y = torch.tensor(ids[1:],  dtype=torch.long)
                yield x, y


def build_dataloader(
    tokenizer: GPT2TokenizerWrapper,
    seq_len: int,
    batch_size: int,
) -> DataLoader:
    dataset = TextDataset(tokenizer=tokenizer, seq_len=seq_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=True,
    )