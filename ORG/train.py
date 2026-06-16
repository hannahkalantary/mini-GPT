"""
train.py — entry point.


Connects every component and starts training for 1000 steps.
This file is intentionally simple: it only wires things together.
All logic lives in the respective modules.
"""
import torch


from config import DataConfig,ModelConfig, TrainConfig
from tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper
from data.dataloader import build_dataloader
from model.transformer import TransformerLM
from training.loss import CrossEntropyLoss
from training.optimizer import build_optimizer
from llm_mini.training.trainer import Trainer
from utils.logger import Logger



def main() -> None:
    data_cfg = DataConfig()          # new, outside config
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()


    torch.manual_seed(42)


    # tokenizer
    tokenizer = GPT2TokenizerWrapper()


    # dataset + dataloader
    loader = build_dataloader(
        data_cfg=data_cfg,
        tokenizer=tokenizer,        # GPT2TokenizerWrapper()
        seq_len=train_cfg.seq_len,
        batch_size=train_cfg.batch_size,
)


    # model
    model = TransformerLM(model_cfg)


    # optimizer
    optimizer = build_optimizer(
        model=model,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )


    # loss, logger, trainer
    loss_fn = CrossEntropyLoss()
    logger  = Logger(log_file="train.log")
    trainer = Trainer(model, loader, optimizer, loss_fn, train_cfg, logger)


    # train for 1000 steps
    trainer.train(10000)



if __name__ == "__main__":
    main()