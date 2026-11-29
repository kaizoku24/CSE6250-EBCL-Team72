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

    if "pretrain_config" in checkpoint:

        saved_val_auc = checkpoint["best_val_auc"]

        model_name = (
            f"EBCL-"
            f"{checkpoint['pretrain_config']['context_length']}"
        )

    else:

        saved_val_auc = (
            checkpoint["validation_metrics"]["auroc"]
        )

        model_name = "Supervised Transformer"

    print("Model:", model_name)
    print("Saved best validation AUROC:", saved_val_auc)


    model = create_model(config)

    incompatible = model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=False
    )

    allowed_missing = {
        "pre_projection.weight",
        "pre_projection.bias",
        "post_projection.weight",
        "post_projection.bias",
        "t.weight",
        "t.bias"
    }

    if "pretrain_config" in checkpoint:
        allowed_missing = set()

    unexpected_missing = (
        set(incompatible.missing_keys) - allowed_missing
    )

    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected missing keys: {unexpected_missing}\n"
            f"Unexpected checkpoint keys: "
            f"{incompatible.unexpected_keys}"
        )

    print("Checkpoint compatibility verified.")
    print("Missing contrastive parameters:",
        incompatible.missing_keys)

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
        "model": model_name,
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