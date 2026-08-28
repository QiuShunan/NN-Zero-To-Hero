from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_bigram_counts(
    counts: torch.Tensor,
    itos: dict[int, str],
    output_path: Path | None = None,
) -> None:
    """Draw a labeled bigram-count matrix and optionally save it."""
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(counts.numpy(), cmap="Blues")

    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            bigram = itos[i] + itos[j]
            ax.text(j, i, bigram, ha="center", va="bottom", color="gray")
            ax.text(j, i, str(counts[i, j].item()), ha="center", va="top", color="gray")

    ax.set_xticks(range(len(itos)), [itos[i] for i in range(len(itos))])
    ax.set_yticks(range(len(itos)), [itos[i] for i in range(len(itos))])
    ax.set_xlabel("next character")
    ax.set_ylabel("current character")
    ax.set_title("Bigram counts")
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150)

    plt.show()
