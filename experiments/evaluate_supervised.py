import argparse
from pathlib import Path

import pandas as pd
import torch

from training.train_supervised import (
    create_model,
    create_loader,
    run_epoch,
    set_seed
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            r"C:\Projects\healthcare-data"
            r"\experiments\supervised_tau512_seed42"
            r"\best_model.pt"
        )
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation"
    )

    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    config = argparse.Namespace(
        **checkpoint["config"]
    )

    set_seed(config.seed)
    torch.set_num_threads(config.threads)

    time_scale = checkpoint["time_scale"]

    print("\nCHECKPOINT INFORMATION")
    print("=" * 60)

    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint["epoch"])
    print("Context length:", config.context_length)
    print("Random seed:", config.seed)

    print(
        "Saved validation AUROC:",
        checkpoint["validation_metrics"]["auroc"]
    )

    # --------------------------------------------------------
    # Restore model
    # --------------------------------------------------------

    model = create_model(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    loader = create_loader(
        args.split,
        config,
        time_scale
    )

    print("\nEVALUATION DATA")
    print("Split:", args.split)
    print("Number of events:", len(loader.dataset))


    metrics = run_epoch(
        model,
        loader,
        description=f"Evaluating {args.split}"
    )

    print("\nEVALUATION RESULTS")
    print("=" * 60)

    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    results = {
        "model": "Supervised Transformer",
        "epoch": checkpoint["epoch"],
        "split": args.split,
        "context_length": config.context_length,
        "seed": config.seed,
        "n_events": len(loader.dataset),
        **metrics
    }

    output_path = (
        args.checkpoint.parent
        / f"{args.split}_metrics.csv"
    )

    pd.DataFrame(
        [results]
    ).to_csv(
        output_path,
        index=False
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()