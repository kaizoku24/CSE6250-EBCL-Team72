import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)

from training.train_supervised import create_model


OUTPUT_ROOT = Path(r"C:\Projects\healthcare-data\experiments")

def parse_args():

    parser = argparse.ArgumentParser(
        description="EBCL contrastive pretraining"
    )

    parser.add_argument(
        "--context-length",
        type=int,
        choices=[32, 64, 128, 256, 512],
        default=512
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT
    )

    return parser.parse_args()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# CREATE PRETRAINING DATALOADERS

def create_pretrain_loader(
    split,
    args,
    time_scale
):

    if split not in ["train", "validation"]:

        raise ValueError(
            "Pretraining only supports train and validation."
        )

    dataset = EBCLDataset(
        split=split,
        context_length=args.context_length,
        mode="pretrain",
        time_scale=time_scale
    )

    generator = torch.Generator()

    generator.manual_seed(args.seed)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(split == "train"),
        collate_fn=ebcl_collate,
        num_workers=0,
        drop_last=True,
        generator=generator
    )

    return loader


# MODEL INTERFACE

def contrastive_forward(model, batch):
    """
    Adapter between our training pipeline and the
    EBCL model implementation.

    This is the only function that should need
    substantial modification if the final model
    interface differs from our current assumptions.
    """

    output = model.pretrain_forward(
        pre=batch["pre"],
        post=batch["post"],
        patient_ids=batch["patient_id"]
    )

    if not isinstance(output, dict):

        raise TypeError(
            "pretrain_forward must return a dictionary."
        )

    if "loss" not in output:

        raise KeyError(
            "Contrastive model must return a loss."
        )

    loss = output["loss"]

    if not isinstance(loss, torch.Tensor):

        raise TypeError(
            "Contrastive loss must be a tensor."
        )

    if loss.ndim != 0:

        raise ValueError(
            "Contrastive loss must be scalar."
        )

    return output


# ============================================================
# 5. RUN ONE EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    optimizer=None,
    description=""
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_events = 0
    processed_batches = 0
    skipped_batches = 0

    progress = tqdm(
        loader,
        desc=description,
        leave=False
    )

    with torch.set_grad_enabled(training):

        for batch in progress:

            # Pretraining must not receive LOS labels
            if "label" in batch:

                raise ValueError(
                    "Downstream labels found in pretraining batch."
                )

            batch_size = len(batch["pre"])

            if batch_size < 2:

                skipped_batches += 1
                continue

            # A batch containing only one patient has no valid negatives under patient masking
            if len(set(batch["patient_id"])) < 2:

                skipped_batches += 1
                continue

            if training:

                optimizer.zero_grad(set_to_none=True)

            output = contrastive_forward(
                model,
                batch
            )

            loss = output["loss"]

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite contrastive loss encountered."
                )

            if training:

                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_size

            total_events += batch_size
            processed_batches += 1

            progress.set_postfix(
                loss=f"{total_loss / total_events:.4f}"
            )

    if total_events == 0:

        raise RuntimeError(
            "No valid contrastive batches were processed."
        )

    return {
        "loss": total_loss / total_events,
        "events": total_events,
        "batches": processed_batches,
        "skipped_batches": skipped_batches
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_val_loss,
    best_epoch,
    epochs_without_improvement,
    time_scale,
    args,
    train_loader
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "best_val_loss":
            best_val_loss,

        "best_epoch":
            best_epoch,

        "epochs_without_improvement":
            epochs_without_improvement,

        "time_scale":
            float(time_scale),

        "config": {
            key: str(value) if isinstance(value, Path)
            else value
            for key, value in vars(args).items()
        },

        "torch_rng_state":
            torch.get_rng_state(),

        "loader_rng_state":
            train_loader.generator.get_state()
    }

    # Write to a temporary file first so that an interrupted
    # save is less likely to corrupt the existing checkpoint.
    temp_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temp_path
    )

    temp_path.replace(path)


# RESTORE CHECKPOINT

def restore_checkpoint(
    path,
    model,
    optimizer,
    train_loader,
    args,
    time_scale
):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    saved_config = checkpoint["config"]

    fixed_parameters = [
        "context_length",
        "batch_size",
        "lr",
        "seed"
    ]

    for parameter in fixed_parameters:

        if saved_config[parameter] != getattr(
            args,
            parameter
        ):

            raise ValueError(
                f"Cannot resume: {parameter} has changed."
            )

    if not np.isclose(
        checkpoint["time_scale"],
        time_scale
    ):

        raise ValueError(
            "Time normalization scale has changed."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"]
    )

    train_loader.generator.set_state(
        checkpoint["loader_rng_state"]
    )

    return checkpoint



def main():

    args = parse_args()

    if args.batch_size < 2:

        raise ValueError(
            "Contrastive batch size must be at least two."
        )

    if args.epochs < 1:

        raise ValueError(
            "Epoch count must be positive."
        )

    if args.patience < 1:

        raise ValueError(
            "Patience must be positive."
        )

    if args.lr <= 0:

        raise ValueError(
            "Learning rate must be positive."
        )

    set_seed(args.seed)

    torch.set_num_threads(args.threads)


    run_name = (
        f"ebcl_pretrain"
        f"_tau{args.context_length}"
        f"_bs{args.batch_size}"
        f"_seed{args.seed}"
    )

    output_dir = args.output_root / run_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_path = output_dir / "best_model.pt"

    latest_path = output_dir / "latest_model.pt"

    history_path = output_dir / "training_history.csv"

    existing_files = any(
        path.exists()
        for path in [
            best_path,
            latest_path,
            history_path
        ]
    )

    if existing_files and not args.resume:

        raise FileExistsError(
            "An existing run was found. "
            "Use --resume to continue training."
        )

    if args.resume and not latest_path.exists():

        raise FileNotFoundError(
            "No latest checkpoint found."
        )


    time_scale = calculate_time_scale()

    train_loader = create_pretrain_loader(
        "train",
        args,
        time_scale
    )

    val_loader = create_pretrain_loader(
        "validation",
        args,
        time_scale
    )


    model = create_model(args)

    if not callable(
        getattr(model, "pretrain_forward", None)
    ):

        raise NotImplementedError(
            "The current EBCL model does not yet "
            "implement pretrain_forward."
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    n_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    start_epoch = 1

    best_val_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []


    if args.resume:

        checkpoint = restore_checkpoint(
            latest_path,
            model,
            optimizer,
            train_loader,
            args,
            time_scale
        )

        start_epoch = checkpoint["epoch"] + 1

        best_val_loss = checkpoint["best_val_loss"]

        best_epoch = checkpoint["best_epoch"]

        epochs_without_improvement = (
            checkpoint["epochs_without_improvement"]
        )

        if history_path.exists():

            history_df = pd.read_csv(history_path)

            history_df = history_df[
                history_df["epoch"] < start_epoch
            ]

            history = history_df.to_dict(
                orient="records"
            )

        print(
            f"Resuming from epoch {start_epoch}"
        )


    print("\nEBCL CONTRASTIVE PRETRAINING")
    print("=" * 70)

    print("Context length:", args.context_length)
    print("Batch size:", args.batch_size)
    print("Maximum epochs:", args.epochs)
    print("Learning rate:", args.lr)
    print("Patience:", args.patience)
    print("Seed:", args.seed)
    print("CPU threads:", args.threads)
    print("Time scale:", time_scale)

    print(
        "Training events:",
        len(train_loader.dataset)
    )

    print(
        "Validation events:",
        len(val_loader.dataset)
    )

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Trainable parameters:", n_parameters)
    print("Output directory:", output_dir)

    if start_epoch > args.epochs:

        print("Requested training is already complete.")
        return


    total_start = time.perf_counter()

    for epoch in range(
        start_epoch,
        args.epochs + 1
    ):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            description=f"Epoch {epoch} - Train"
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer=None,
            description=f"Epoch {epoch} - Validation"
        )

        elapsed_minutes = (
            time.perf_counter() - epoch_start
        ) / 60

        train_loss = train_metrics["loss"]

        val_loss = val_metrics["loss"]

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss

            best_epoch = epoch

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1


        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "val_loss": val_loss,

            "train_events":
                train_metrics["events"],

            "val_events":
                val_metrics["events"],

            "train_batches":
                train_metrics["batches"],

            "val_batches":
                val_metrics["batches"],

            "train_skipped_batches":
                train_metrics["skipped_batches"],

            "val_skipped_batches":
                val_metrics["skipped_batches"],

            "epoch_minutes":
                elapsed_minutes
        })

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        save_checkpoint(
            latest_path,
            model,
            optimizer,
            epoch,
            best_val_loss,
            best_epoch,
            epochs_without_improvement,
            time_scale,
            args,
            train_loader
        )


        if improved:

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                best_val_loss,
                best_epoch,
                epochs_without_improvement,
                time_scale,
                args,
                train_loader
            )

   

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {train_loss:.6f} | "
            f"Val loss: {val_loss:.6f} | "
            f"Time: {elapsed_minutes:.2f} min"
        )

        if improved:

            print("New best checkpoint saved.")

        else:

            print(
                "Epochs without improvement: "
                f"{epochs_without_improvement}"
                f"/{args.patience}"
            )

        if epochs_without_improvement >= args.patience:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break


    total_minutes = (
        time.perf_counter() - total_start
    ) / 60

    print("\nPRETRAINING COMPLETE")
    print("=" * 70)

    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: {best_val_loss:.6f}"
    )

    print(
        f"Session runtime: {total_minutes:.2f} minutes"
    )

    print("Best checkpoint:", best_path)
    print("Latest checkpoint:", latest_path)
    print("Training history:", history_path)


if __name__ == "__main__":

    main()