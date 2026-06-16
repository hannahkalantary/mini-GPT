"""
utils/logger.py

Thin wrapper around Python's stdlib logging.
Writes timestamped messages to stdout and optionally a file.
Swap this for W&B / TensorBoard by changing this file alone.
"""
import logging
from typing import Optional


class Logger:

    def __init__(self, log_file: Optional[str] = "train.log") -> None:
        handlers: list[logging.Handler] = [logging.StreamHandler()]
        if log_file:
            handlers.append(logging.FileHandler(log_file, mode="w"))

        logging.basicConfig(
            format="%(asctime)s  %(message)s",
            datefmt="%H:%M:%S",
            level=logging.INFO,
            handlers=handlers,
            force=True,
        )
        self._log = logging.getLogger("llm")

    def info(self, msg: str) -> None:
        self._log.info(msg)
