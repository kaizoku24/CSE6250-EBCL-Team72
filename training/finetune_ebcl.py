import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets.ebcl_dataset import calculate_time_scale

from training.train_supervised import (
    set_seed,
    create_model,
    create_loader,
    run_epoch
)


OUTPUT_ROOT = Path(r"C:\Projects\healthcare-data\experiments")


def parse_args():

    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained EBCL encoder"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--context-length",
        type=int,
        default=512
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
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
        default=5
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
        "--freeze-encoder",
        action="store_true"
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


# IDENTIFY ENCODER PARAMETERS

ENCODER_PREFIXES = (
    "date_embedder.",
    "cont_value_embedder.",
    "cat_value_embedder.",
    "variable_embedder.",
    "encoder.",
    "attention."
)


def is_encoder_parameter(name):

    return name.startswith(ENCODER_PREFIXES)


# TRANSFER PRETRAINED ENCODER

def transfer_encoder(model, checkpoint):

    source_state = checkpoint["model_state_dict"]

    target_state = model.state_dict()

    encoder_keys = [
        key
        for key in target_state
        if is_encoder_parameter(key)
    ]

    if not encoder_keys:

        raise RuntimeError(
            "No encoder parameters were identified."
        )

    for prefix in ENCODER_PREFIXES:

        if not any(
            key.startswith(prefix)
            for key in encoder_keys
        ):

            raise RuntimeError(
                f"Encoder component not found: {prefix}. "
                "Check the final model parameter names."
            )

    transferred = []

    for key in encoder_keys:

        if key not in source_state:

            raise KeyError(
                f"Missing pretrained encoder parameter: {key}"
            )

        if source_state[key].shape != target_state[key].shape:

            raise ValueError(
                f"Shape mismatch for {key}: "
                f"{source_state[key].shape} versus "
                f"{target_state[key].shape}"
            )

        target_state[key] = source_state[key].clone()

        transferred.append(key)

    model.load_state_dict(
        target_state,
        strict=True
    )

    loaded_state = model.state_dict()

    for key in transferred:

        if not torch.equal(
            loaded_state[key],
            source_state[key]
        ):

            raise RuntimeError(
                f"Weight transfer failed for {key}"
            )

    transferred_elements = sum(
        source_state[key].numel()
        for key in transferred
    )

    print("\nPRETRAINED WEIGHT TRANSFER")
    print("=" * 60)

    print(
        "Transferred tensors:",
        len(transferred)
    )

    print(
        "Transferred elements:",
        transferred_elements
    )

    print("\nTransferred components:")

    for key in transferred:

        print(" ", key)

    print("\nComponents not transferred:")

    for key in target_state:

        if key not in transferred:

            print(" ", key)

    return transferred



def freeze_encoder(model):

    frozen_parameters = 0

    for name, parameter in model.named_parameters():

        if is_encoder_parameter(name):

            parameter.requires_grad = False

            frozen_parameters += parameter.numel()

    print(
        "Frozen encoder parameters:",
        frozen_parameters
    )


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_epoch,
    best_val_auc,
    epochs_without_improvement,
    args,
    time_scale,
    pretrain_config,
    train_loader,
    history
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "best_epoch":
            best_epoch,

        "best_val_auc":
            best_val_auc,

        "epochs_without_improvement":
            epochs_without_improvement,

        "time_scale":
            float(time_scale),

        "config": {
            key: str(value) if isinstance(value, Path)
            else value
            for key, value in vars(args).items()
        },

        "pretrain_config":
            pretrain_config,

        "torch_rng_state":
            torch.get_rng_state(),

        "loader_rng_state":
            train_loader.generator.get_state(),

        "history":
            history
    }

    temp_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temp_path
    )

    temp_path.replace(path)



def main():

    args = parse_args()

    if not args.checkpoint.exists():

        raise FileNotFoundError(
            f"Pretrained checkpoint not found: "
            f"{args.checkpoint}"
        )

    if args.epochs < 1 or args.patience < 1:

        raise ValueError(
            "Epochs and patience must be positive."
        )

    if args.batch_size < 1 or args.lr <= 0:

        raise ValueError(
            "Invalid batch size or learning rate."
        )

    set_seed(args.seed)

    torch.set_num_threads(args.threads)

    pretrained = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    pretrain_config = pretrained["config"]

    pretrain_tau = pretrain_config["context_length"]

    pretrain_batch_size = pretrain_config["batch_size"]

    pretrain_seed = pretrain_config["seed"]

    mode = (
        "frozen_probe"
        if args.freeze_encoder
        else "finetune"
    )

    run_name = (
        f"ebcl_{mode}"
        f"_pretau{pretrain_tau}"
        f"_prebs{pretrain_batch_size}"
        f"_preseed{pretrain_seed}"
        f"_downtau{args.context_length}"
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

    if not args.resume:

        if any(
            path.exists()
            for path in [
                best_path,
                latest_path,
                history_path
            ]
        ):

            raise FileExistsError(
                "An existing fine-tuning run was found. "
                "Use --resume to continue."
            )

    elif not latest_path.exists():

        raise FileNotFoundError(
            "No fine-tuning checkpoint available to resume."
        )

    time_scale = calculate_time_scale()

    if not np.isclose(
        time_scale,
        pretrained["time_scale"]
    ):

        raise ValueError(
            "Pretraining and fine-tuning time scales differ."
        )


    train_loader = create_loader(
        "train",
        args,
        time_scale
    )

    val_loader = create_loader(
        "validation",
        args,
        time_scale
    )


    model = create_model(args)

    if not args.resume:

        transfer_encoder(
            model,
            pretrained
        )

    if args.freeze_encoder:

        freeze_encoder(model)


    optimizer = torch.optim.Adam(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=args.lr
    )

    
    start_epoch = 1
    best_epoch = 0
    best_val_auc = float("-inf")
    epochs_without_improvement = 0
    history = []

    if args.resume:

        checkpoint = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=True
        )

        fixed_parameters = [
            "context_length",
            "batch_size",
            "lr",
            "seed",
            "freeze_encoder"
        ]

        for key in fixed_parameters:

            if checkpoint["config"][key] != getattr(
                args,
                key
            ):

                raise ValueError(
                    f"Cannot resume: {key} has changed."
                )

        if checkpoint["config"]["checkpoint"] != str(
            args.checkpoint
        ):

            raise ValueError(
                "Pretrained checkpoint path has changed."
            )

        if checkpoint["pretrain_config"] != pretrain_config:

            raise ValueError(
                "Pretraining configuration has changed."
            )

        if not np.isclose(
            checkpoint["time_scale"],
            time_scale
        ):

            raise ValueError(
                "Time normalization has changed."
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

        start_epoch = checkpoint["epoch"] + 1

        best_epoch = checkpoint["best_epoch"]

        best_val_auc = checkpoint["best_val_auc"]

        epochs_without_improvement = (
            checkpoint["epochs_without_improvement"]
        )

        history = checkpoint["history"]

        print(
            f"Resuming from epoch {start_epoch}"
        )

    print("\nEBCL SUPERVISED FINE-TUNING")
    print("=" * 70)
    print("Pretraining context:", pretrain_tau)
    print("Downstream context:", args.context_length)
    print("Pretraining batch size:", pretrain_batch_size)

    print("Downstream batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    print("Maximum epochs:", args.epochs)
    print("Patience:", args.patience)
    print("Seed:", args.seed)
    print("Frozen encoder:", args.freeze_encoder)

    print("Training events:", len(train_loader.dataset))

    print("Validation events:", len(val_loader.dataset))

    print("Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("Output directory:", output_dir)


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

        val_auc = val_metrics["auroc"]

        if not np.isfinite(val_auc):

            raise RuntimeError(
                "Non-finite validation AUROC."
            )

        improved = val_auc > best_val_auc

        if improved:

            best_val_auc = val_auc

            best_epoch = epoch

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        row = {
            "epoch": epoch,
            "epoch_minutes": elapsed_minutes
        }

        row.update({
            f"train_{key}": value
            for key, value in train_metrics.items()
        })

        row.update({
            f"val_{key}": value
            for key, value in val_metrics.items()
        })

        history.append(row)

        if improved:

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                best_epoch,
                best_val_auc,
                epochs_without_improvement,
                args,
                time_scale,
                pretrain_config,
                train_loader,
                history
            )

        save_checkpoint(
            latest_path,
            model,
            optimizer,
            epoch,
            best_epoch,
            best_val_auc,
            epochs_without_improvement,
            args,
            time_scale,
            pretrain_config,
            train_loader,
            history
        )

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {train_metrics['loss']:.6f} | "
            f"Val loss: {val_metrics['loss']:.6f} | "
            f"Val AUROC: {val_auc:.6f} | "
            f"Time: {elapsed_minutes:.2f} min"
        )

        if improved:

            print("New best checkpoint saved.")

        if epochs_without_improvement >= args.patience:

            print(
                f"Early stopping at epoch {epoch}."
            )

            break

    total_minutes = (
        time.perf_counter() - total_start
    ) / 60

    print("\nFINE-TUNING COMPLETE")
    print("=" * 70)
    print("Pretraining context:", pretrain_tau)
    print("Best epoch:", best_epoch)
    print(f"Best validation AUROC: {best_val_auc:.6f}")
    print(f"Session runtime: {total_minutes:.2f} minutes")
    print("Best checkpoint:", best_path)
    print("Latest checkpoint:", latest_path)
    print("Training history:", history_path)


if __name__ == "__main__":

    main()