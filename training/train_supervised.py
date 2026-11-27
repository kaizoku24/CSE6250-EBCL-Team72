import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score
)

from torch.utils.data import DataLoader
from pyhealth.datasets import create_sample_dataset
from tqdm import tqdm

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)

from model_draft import EBCL


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--evaluate-test", action="store_true")

    return parser.parse_args()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# PYHEALTH METADATA

def create_metadata():

    samples = [
        {
            "patient_id": f"synthetic_patient_{i}",
            "record_id": f"synthetic_record_{i}",
            "pre": {
                "cont": {
                    "date": [-0.5, -0.1],
                    "variable": [0, 1],
                    "value": [0.2, -0.3]
                },
                "cat": {
                    "date": [],
                    "variable": [],
                    "value": []
                }
            },
            "label": i
        }
        for i in range(2)
    ]

    return create_sample_dataset(
        samples=samples,
        input_schema={"pre": "raw"},
        output_schema={"label": "binary"}
    )


def create_loader(split, args, time_scale):

    dataset = EBCLDataset(
        split=split,
        context_length=args.context_length,
        mode="supervised",
        time_scale=time_scale
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(split == "train"),
        collate_fn=ebcl_collate,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed)
    )

    return loader


def create_model(args):

    return EBCL(
        dataset=create_metadata(),
        n_variable=370,
        n_cat_value=1,
        embed_size=32,
        seq_len=args.context_length,
        dim_feedforward=128,
        nhead=4,
        num_layers=2,
        dropout=0.5
    ).to("cpu")


# EVALUATION METRICS

def calculate_metrics(labels, probabilities):

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    predictions = (probabilities >= 0.5).astype(int)

    return {
        "auroc": roc_auc_score(labels, probabilities),
        "auprc": average_precision_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predictions)
    }


# TRAINING AND EVALUATION

def run_epoch(model, loader, optimizer=None, description=""):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    progress = tqdm(
        loader,
        desc=description,
        leave=False
    )

    with torch.set_grad_enabled(training):

        for batch in progress:

            if training:
                optimizer.zero_grad(set_to_none=True)

            output = model(**batch)

            loss = output["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected")

            if training:
                loss.backward()
                optimizer.step()

            labels = (
                output["y_true"]
                .detach()
                .cpu()
                .reshape(-1)
                .numpy()
            )

            probabilities = (
                output["y_prob"]
                .detach()
                .cpu()
                .reshape(-1)
                .numpy()
            )

            batch_size = len(labels)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels)
            all_probabilities.extend(probabilities)

            progress.set_postfix(
                loss=f"{total_loss / total_samples:.4f}"
            )

    metrics = calculate_metrics(
        all_labels,
        all_probabilities
    )

    metrics["loss"] = total_loss / total_samples

    return metrics


# TRAINING FUNCTION

def main():

    args = parse_args()

    set_seed(args.seed)
    torch.set_num_threads(args.threads)

    output_dir = (
        Path(r"C:\Projects\healthcare-data")
        / "experiments"
        / (
            f"supervised_tau{args.context_length}"
            f"_seed{args.seed}"
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "best_model.pt"
    history_path = output_dir / "training_history.csv"

    time_scale = calculate_time_scale()

    train_loader = create_loader(
        "train", args, time_scale
    )

    val_loader = create_loader(
        "validation", args, time_scale
    )

    print("Training events:", len(train_loader.dataset))
    print("Validation events:", len(val_loader.dataset))


    # Initialize model

    model = create_model(args)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    print("\nMODEL CONFIGURATION")
    print(vars(args))

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    # Training

    best_auroc = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 70)

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            description="Training"
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            description="Validation"
        )

        elapsed = (
            time.perf_counter() - epoch_start
        ) / 60

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_auroc": train_metrics["auroc"],
            "train_auprc": train_metrics["auprc"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_minutes": elapsed
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        print(
            f"Train loss: {train_metrics['loss']:.4f} | "
            f"AUROC: {train_metrics['auroc']:.4f} | "
            f"AUPRC: {train_metrics['auprc']:.4f}"
        )

        print(
            f"Val loss:   {val_metrics['loss']:.4f} | "
            f"AUROC: {val_metrics['auroc']:.4f} | "
            f"AUPRC: {val_metrics['auprc']:.4f}"
        )

        print(f"Epoch time: {elapsed:.2f} minutes")


        if val_metrics["auroc"] > best_auroc:

            best_auroc = val_metrics["auroc"]
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_metrics": val_metrics,
                    "time_scale": time_scale,
                    "config": vars(args)
                },
                checkpoint_path
            )

            print("New best model saved.")

        else:

            epochs_without_improvement += 1

            print(
                "Epochs without improvement:",
                epochs_without_improvement
            )


        if epochs_without_improvement >= args.patience:

            print("\nEarly stopping triggered.")
            break

  
    # Training summary

    total_minutes = (
        time.perf_counter() - training_start
    ) / 60

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print("Best epoch:", best_epoch)
    print(f"Best validation AUROC: {best_auroc:.4f}")
    print(f"Total training time: {total_minutes:.2f} minutes")
    print("Checkpoint:", checkpoint_path)
    print("Training history:", history_path)


    if args.evaluate_test:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        test_loader = create_loader(
            "test", args, time_scale
        )

        test_metrics = run_epoch(
            model,
            test_loader,
            description="Testing"
        )

        print("\nTEST RESULTS")
        print("=" * 70)

        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        pd.DataFrame(
            [test_metrics]
        ).to_csv(
            output_dir / "test_metrics.csv",
            index=False
        )


if __name__ == "__main__":
    main()