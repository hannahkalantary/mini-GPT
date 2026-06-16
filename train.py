"""
Connects every component and starts training.
"""
import torch

from config import DataConfig,ModelConfig, TrainConfig
from tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper
from data.dataloader import build_dataloader
from model.transformer import TransformerLM
from training.loss import CrossEntropyLoss
from training.optimizer import build_optimizer
from training.trainer import Trainer
from utils.logger import Logger


def main() -> None:
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    torch.manual_seed(42)

    # tokenizer — constant, lives outside config
    tokenizer = GPT2TokenizerWrapper()

    # two loaders: same dataset config, different splits
    train_loader = build_dataloader(
        data_cfg=DataConfig(dataset_split="train"),
        tokenizer=tokenizer,
        seq_len=train_cfg.seq_len,
        batch_size=train_cfg.batch_size,
    )
    val_loader = build_dataloader(
        data_cfg=DataConfig(dataset_split="validation"),
        tokenizer=tokenizer,
        seq_len=train_cfg.seq_len,
        batch_size=train_cfg.batch_size,
    )

    model     = TransformerLM(model_cfg)
    optimizer = build_optimizer(model, train_cfg.learning_rate, train_cfg.weight_decay)
    loss_fn   = CrossEntropyLoss()
    logger    = Logger(log_file="train.log")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,        
        optimizer=optimizer,
        loss_fn=loss_fn,
        config=train_cfg,
        logger=logger,
    )

    trainer.train(train_cfg.max_steps)   


if __name__ == "__main__":
    main()