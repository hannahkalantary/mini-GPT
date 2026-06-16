import torch
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset

from config import DataConfig


class TextDataset(IterableDataset):

    def __init__(self, data_cfg: DataConfig, tokenizer, seq_len: int) -> None:
        self.data_cfg  = data_cfg
        self.tokenizer = tokenizer
        self.seq_len   = seq_len

    def __iter__(self):
        stream = load_dataset(
            self.data_cfg.dataset_path,
            name=self.data_cfg.dataset_name,
            split=self.data_cfg.dataset_split,
            streaming=True,
        )

        buffer: list[int] = []
        chunk = self.seq_len + 1

        for example in stream:
            text = example[self.data_cfg.text_field].strip()
            if not text:
                continue
            buffer.extend(self.tokenizer.encode(text))

            while len(buffer) >= chunk:
                ids    = buffer[:chunk]
                buffer = buffer[chunk:]
                x = torch.tensor(ids[:-1], dtype=torch.long)
                y = torch.tensor(ids[1:],  dtype=torch.long)
                yield x, y


def build_dataloader(data_cfg: DataConfig, tokenizer, seq_len: int, batch_size: int) -> DataLoader:
    dataset = TextDataset(data_cfg=data_cfg, tokenizer=tokenizer, seq_len=seq_len)
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        num_workers=0, 
        pin_memory=True)