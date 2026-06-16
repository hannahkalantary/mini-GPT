"""
inference.py — interactive text generation interface.

Load a trained checkpoint and generate text from a prompt.

Usage:
    python3.10 inference.py
    python3.10 inference.py --checkpoint checkpoints/ckpt_step01000.pt
    python3.10 inference.py --checkpoint checkpoints/ckpt_step01000.pt --max_new_tokens 200
"""
import argparse
import torch

from config import ModelConfig
from model.transformer import TransformerLM
from tokenizer.gpt2_tokenizer import GPT2TokenizerWrapper


# ------------------------------------------------------------------ #
# Generation
# ------------------------------------------------------------------ #

@torch.no_grad()
def generate(
    model: TransformerLM,
    tokenizer: GPT2TokenizerWrapper,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float  = 0.8,
    top_k: int          = 50,
    device: str         = "cuda",
) -> str:
    """
    Autoregressive generation with temperature scaling and top-k sampling.

    temperature:  < 1.0 → more focused/repetitive
                  > 1.0 → more random/creative
    top_k:        only sample from the k most likely next tokens
    """
    model.eval()

    ids = tokenizer.encode(prompt)
    x   = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)

    for _ in range(max_new_tokens):
        # crop context to block_size if needed
        x_cond = x if x.size(1) <= model.cfg.block_size else x[:, -model.cfg.block_size:]

        logits = model(x_cond)            # (1, T, vocab_size)
        logits = logits[:, -1, :]         # last position only → (1, vocab_size)

        # temperature scaling
        logits = logits / temperature

        # top-k: zero out all logits except the top k
        if top_k is not None:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, -1:]] = float("-inf")

        probs     = torch.softmax(logits, dim=-1)
        next_id   = torch.multinomial(probs, num_samples=1)   # (1, 1)
        x         = torch.cat([x, next_id], dim=1)            # append to sequence

    generated_ids = x[0, len(ids):].tolist()   # only the new tokens
    return tokenizer.decode(generated_ids)


# ------------------------------------------------------------------ #
# Interface
# ------------------------------------------------------------------ #

def load_model(checkpoint_path: str, device: str) -> TransformerLM:
    """Load model weights from a checkpoint file."""
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt  = torch.load(checkpoint_path, map_location=device)
    cfg   = ModelConfig()
    model = TransformerLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    step = ckpt.get("step", "?")
    print(f"Model loaded  |  trained for {step} steps  |  params: {model.num_params():,}")
    return model


def interactive_loop(
    model: TransformerLM,
    tokenizer: GPT2TokenizerWrapper,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: str,
) -> None:
    """REPL — read prompt, print completion, repeat."""
    print("\n" + "="*60)
    print("  LLM Inference Interface")
    print("  Type a prompt and press Enter to generate.")
    print("  Commands:  :temp 0.9    → change temperature")
    print("             :tokens 200  → change max new tokens")
    print("             :quit        → exit")
    print("="*60 + "\n")

    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not prompt:
            continue

        # handle commands
        if prompt == ":quit":
            print("Exiting.")
            break
        elif prompt.startswith(":temp "):
            try:
                temperature = float(prompt.split()[1])
                print(f"  temperature → {temperature}")
            except ValueError:
                print("  Usage: :temp 0.8")
            continue
        elif prompt.startswith(":tokens "):
            try:
                max_new_tokens = int(prompt.split()[1])
                print(f"  max_new_tokens → {max_new_tokens}")
            except ValueError:
                print("  Usage: :tokens 200")
            continue

        # generate
        print("\nGenerating...\n")
        output = generate(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )
        print(f"{prompt}{output}")
        print("\n" + "-"*60 + "\n")


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(description="LLM text generation interface")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to checkpoint .pt file (default: latest in checkpoints/)"
    )
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature",    type=float, default=0.8)
    parser.add_argument("--top_k",          type=int, default=50)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # find latest checkpoint automatically if none specified
    if args.checkpoint is None:
        import os, glob
        ckpts = sorted(glob.glob("checkpoints/ckpt_step*.pt"))
        if not ckpts:
            print("No checkpoints found. Train the model first with: python3.10 train.py")
            return
        args.checkpoint = ckpts[-1]   # most recent

    tokenizer = GPT2TokenizerWrapper()
    model     = load_model(args.checkpoint, device)

    interactive_loop(
        model, tokenizer,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )


if __name__ == "__main__":
    main()
