from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


output_dir = Path(
    r"C:\Projects\healthcare-data"
    r"\experiments\supervised_tau512_seed42"
)

history = pd.read_csv(
    output_dir / "training_history.csv"
)

best_epoch = int(
    history.loc[
        history["val_auroc"].idxmax(),
        "epoch"
    ]
)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

metrics = [
    ("loss", "Binary Cross-Entropy Loss"),
    ("auroc", "AUROC"),
    ("auprc", "AUPRC"),
    ("accuracy", "Accuracy")
]

for metric, title in metrics:

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        history["epoch"],
        history[f"train_{metric}"],
        marker="o",
        label="Training"
    )

    ax.plot(
        history["epoch"],
        history[f"val_{metric}"],
        marker="s",
        label="Validation"
    )

    ax.axvline(
        best_epoch,
        linestyle="--",
        color="gray",
        alpha=0.7,
        label=f"Selected epoch ({best_epoch})"
    )

    ax.set_title(
        f"Supervised Transformer — {title}"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_xticks(history["epoch"])

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{metric}_learning_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("Learning curves saved to:", output_dir)