import torch.nn.functional as F
from torch import Tensor


class CrossEntropyLoss:
    """Mean cross-entropy over every (batch, position) token pair."""

    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Args:
            logits:  (B, T, vocab_size)
            targets: (B, T)

        Returns:
            Scalar loss tensor.
        """
        B, T, V = logits.shape
        return F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
