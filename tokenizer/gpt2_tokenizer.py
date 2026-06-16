from transformers import GPT2TokenizerFast


class GPT2TokenizerWrapper:
    """Lightweight wrapper around GPT2TokenizerFast.

    We load the tokenizer weights from HuggingFace but own the interface.
    This keeps the model and data pipeline decoupled from transformers internals.
    """

    def __init__(self) -> None:
        self._tok = GPT2TokenizerFast.from_pretrained("gpt2")
        # GPT-2 has no official pad token; reuse eos so batching works
        self._tok.pad_token = self._tok.eos_token

    # ------------------------------------------------------------------ #

    @property
    def vocab_size(self) -> int:
        return self._tok.vocab_size          # 50 257

    @property
    def eos_token_id(self) -> int:
        return self._tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        """Text → list of token ids (no special tokens added)."""
        return self._tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        """Token ids → text."""
        return self._tok.decode(ids, skip_special_tokens=True)
