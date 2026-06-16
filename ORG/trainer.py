"""
training/trainer.py

Manual training loop — every step is written out explicitly so the
control flow is transparent and easy to modify.

Each step:
    1. fetch batch
    2. forward pass  → logits
    3. compute loss
    4. zero gradients
    5. backward pass
    6. gradient clipping
    7. optimizer step
    8. log
    9. (optional) save checkpoint

After the loop: saves a loss curve PNG via utils/plot.py
"""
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
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: CrossEntropyLoss,
        config,
        logger: Logger,
    ) -> None:
        self.model     = model
        self.loader    = loader
        self.optimizer = optimizer
        self.loss_fn   = loss_fn
        self.cfg       = config
        self.logger    = logger

        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        os.makedirs(config.ckpt_dir, exist_ok=True)

    # ------------------------------------------------------------------ #

    def train(self, max_steps: int, start_step: int = 0) -> None:
        """Run the training loop for `max_steps` steps."""
        self.model.train()
        self.logger.info(
            f"Training on {self.device}  |  params: {self.model.num_params():,}"
        )

        data_iter = iter(self.loader)
        t0        = time.time()

        # track loss history for the plot
        log_steps:  list[int]   = []
        log_losses: list[float] = []

        for step in range(start_step + 1, start_step + max_steps + 1):

            # --- 1. fetch batch ---------------------------------------
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(self.loader)
                x, y = next(data_iter)

            x = x.to(self.device)
            y = y.to(self.device)

            # --- 2. forward -------------------------------------------
            logits = self.model(x)

            # --- 3. loss ----------------------------------------------
            loss = self.loss_fn(logits, y)

            # --- 4. zero gradients ------------------------------------
            self.optimizer.zero_grad(set_to_none=True)

            # --- 5. backward ------------------------------------------
            loss.backward()

            # --- 6. gradient clipping ---------------------------------
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip
            )

            # --- 7. optimizer step ------------------------------------
            self.optimizer.step()

            # --- 8. logging -------------------------------------------
            if step % self.cfg.log_interval == 0:
                elapsed = time.time() - t0
                lr      = self.optimizer.param_groups[0]["lr"]
                loss_val = loss.item()
                self.logger.info(
                    f"step {step:>5}/{start_step + max_steps}"
                    f"  loss {loss_val:.4f}"
                    f"  lr {lr:.2e}"
                    f"  time {elapsed:.1f}s"
                )
                log_steps.append(step)
                log_losses.append(loss_val)

            # --- 9. checkpoint ----------------------------------------
            if step % self.cfg.ckpt_interval == 0:
                self._save(step)

        total = time.time() - t0
        self.logger.info(f"Done — {max_steps} steps in {total:.1f}s")

        # save loss curve plot
        if log_steps:
            save_loss_curve(log_steps, log_losses, path="loss_curve.png")

    # ------------------------------------------------------------------ #

    def _save(self, step: int) -> None:
        path = os.path.join(self.cfg.ckpt_dir, f"ckpt_step{step:05d}.pt")
        torch.save({
            "step":                 step,
            "model_state_dict":     self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
        self.logger.info(f"checkpoint → {path}")