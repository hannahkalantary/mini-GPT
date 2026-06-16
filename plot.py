"""
utils/plot.py

Saves a training loss curve as a PNG after training completes.
No display needed — works on a headless server.
"""
import matplotlib
matplotlib.use("Agg")   # headless backend — no screen required on server
import matplotlib.pyplot as plt


def save_loss_curve(
    steps: list[int],
    losses: list[float],
    val_steps: list[int] = (),    # ← add
    val_losses: list[float] = (), # ← add
    path: str = "loss_curve.png",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(steps, losses, linewidth=1.5, color="#4C72B0", label="train loss")

    # smoothed train line
    if len(losses) >= 10:
        smooth = [
            sum(losses[max(0, i-9):i+1]) / len(losses[max(0, i-9):i+1])
            for i in range(len(losses))
        ]
        ax.plot(steps, smooth, linewidth=2.5, color="#DD8452", label="smoothed")

    # val loss line                           ← add this block
    if val_steps:
        ax.plot(val_steps, val_losses, linewidth=2.0, color="#55A868",
                linestyle="--", label="val loss")

    ax.set_xlabel("Step",  fontsize=13)
    ax.set_ylabel("Loss",  fontsize=13)
    ax.set_title("Training loss", fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Loss curve saved → {path}")