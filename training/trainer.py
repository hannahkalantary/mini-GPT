"""

Each step:
    1. set learning rate (cosine schedule with warmup)
    2. accumulate gradients over grad_accum_steps micro-batches
    3. clip gradients
    4. optimizer step
    5. log
    6. eval on validation set
    7. save checkpoint
"""
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.loss import CrossEntropyLoss
from utils.logger import Logger
from plot import save_loss_curve


class Trainer:

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: CrossEntropyLoss,
        config,
        logger: Logger,
    ) -> None:
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.optimizer    = optimizer
        self.loss_fn      = loss_fn
        self.cfg          = config
        self.logger       = logger

        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        os.makedirs(config.ckpt_dir, exist_ok=True)

    # ------------------------------------------------------------------ #

    def _get_lr(self, step: int) -> float:
        """Cosine decay with linear warmup."""
        if step < self.cfg.warmup_steps:
            return self.cfg.learning_rate * step / self.cfg.warmup_steps
        if step > self.cfg.lr_decay_steps:
            return self.cfg.min_lr

        ratio = (step - self.cfg.warmup_steps) / (
            self.cfg.lr_decay_steps - self.cfg.warmup_steps
        )
        coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
        return self.cfg.min_lr + coeff * (
            self.cfg.learning_rate - self.cfg.min_lr
        )

    # ------------------------------------------------------------------ #

    def train(self, max_steps: int, start_step: int = 0) -> None:
        """Run the training loop for `max_steps` steps."""
        self.model.train()
        self.logger.info(
            f"Training on {self.device}  |  params: {self.model.num_params():,}"
        )

        data_iter = iter(self.train_loader)
        t0        = time.time()

        train_steps:  list[int]   = []
        train_losses: list[float] = []
        val_steps:    list[int]   = []
        val_losses:   list[float] = []

        for step in range(start_step + 1, start_step + max_steps + 1):

            # set learning rate
            lr = self._get_lr(step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # gradient accumulation 
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for micro_step in range(self.cfg.grad_accum_steps):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    x, y = next(data_iter)

                x = x.to(self.device)
                y = y.to(self.device)

                logits = self.model(x)
                loss = self.loss_fn(logits, y) / self.cfg.grad_accum_steps
                loss.backward()
                accum_loss += loss.item()

            # gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip
            )

            # optimizer step
            self.optimizer.step()

            # logging 
            if step % self.cfg.log_interval == 0:
                elapsed = time.time() - t0
                self.logger.info(
                    f"step {step:>5}/{start_step + max_steps}"
                    f"  train_loss {accum_loss:.4f}"
                    f"  lr {lr:.2e}"
                    f"  time {elapsed:.1f}s"
                )
                train_steps.append(step)
                train_losses.append(accum_loss)

            # eval
            if step % self.cfg.eval_interval == 0:
                val_loss = self._evaluate()
                self.logger.info(
                    f"step {step:>5}/{start_step + max_steps}"
                    f"  val_loss  {val_loss:.4f}"
                )
                val_steps.append(step)
                val_losses.append(val_loss)

            # checkpoint
            if step % self.cfg.ckpt_interval == 0:
                self._save(step)

        total = time.time() - t0
        self.logger.info(f"Done — {max_steps} steps in {total:.1f}s")

        if train_steps:
            save_loss_curve(
                train_steps, train_losses,
                val_steps,   val_losses,
                path="loss_curve.png",
            )

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _evaluate(self) -> float:
        """Average val loss over cfg.eval_iters batches."""
        self.model.eval()
        val_iter   = iter(self.val_loader)
        total_loss = 0.0
        n_batches  = 0

        for _ in range(self.cfg.eval_iters):
            try:
                x, y = next(val_iter)
            except StopIteration:
                break
            x, y = x.to(self.device), y.to(self.device)
            total_loss += self.loss_fn(self.model(x), y).item()
            n_batches  += 1

        self.model.train()
        return total_loss / n_batches if n_batches > 0 else float("nan")

    # ------------------------------------------------------------------ #

    def _save(self, step: int) -> None:
        path = os.path.join(self.cfg.ckpt_dir, f"ckpt_step{step:05d}.pt")
        torch.save({
            "step":                 step,
            "model_state_dict":     self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
        self.logger.info(f"checkpoint → {path}")