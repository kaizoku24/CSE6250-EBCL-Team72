import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from training.train_supervised import create_model

from training.train_ebcl import (
    set_seed,
    create_pretrain_loader,
    contrastive_forward
)

from datasets.ebcl_dataset import calculate_time_scale


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_ROOT = Path(
    r"C:\Projects\healthcare-data\experiments"
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Benchmark EBCL contrastive training"
    )

    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        choices=[32, 64, 128, 256, 512],
        default=[32, 128, 512]
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64]
    )

    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=5
    )

    parser.add_argument(
        "--timed-batches",
        type=int,
        default=20
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4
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
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT
    )

    return parser.parse_args()


# EXECUTE ONE CONTRASTIVE STEP

def run_step(model, batch, optimizer=None):

    if "label" in batch:
        raise ValueError(
            "LOS labels must not be used during pretraining."
        )

    batch_size = len(batch["patient_id"])

    if batch_size < 2:
        return None

    if len(set(batch["patient_id"])) < 2:
        return None

    training = optimizer is not None

    if training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):

        output = contrastive_forward(
            model,
            batch
        )

        loss = output["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite contrastive loss."
            )

        if training:

            loss.backward()
            optimizer.step()

    return loss.item()


def benchmark_loader(
    model,
    loader,
    warmup_batches,
    timed_batches,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    iterator = iter(loader)

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    warmup_completed = 0

    while warmup_completed < warmup_batches:

        batch = next(iterator, None)

        if batch is None:
            break

        loss = run_step(
            model,
            batch,
            optimizer
        )

        if loss is not None:
            warmup_completed += 1


    batch_times = []
    losses = []

    total_events = 0
    skipped_batches = 0

    pre_lengths = []
    post_lengths = []

    while len(batch_times) < timed_batches:

        start = time.perf_counter()

        batch = next(iterator, None)

        if batch is None:
            break

        loss = run_step(
            model,
            batch,
            optimizer
        )

        elapsed = time.perf_counter() - start

        if loss is None:

            skipped_batches += 1
            continue

        batch_times.append(elapsed)
        losses.append(loss)

        total_events += len(batch["patient_id"])

        pre_lengths.extend([
            len(sample["cont"]["date"])
            for sample in batch["pre"]
        ])

        post_lengths.extend([
            len(sample["cont"]["date"])
            for sample in batch["post"]
        ])

    if not batch_times:
        raise RuntimeError(
            "No valid timed batches were processed."
        )

    total_seconds = sum(batch_times)

    mean_batch_seconds = np.mean(batch_times)

    estimated_epoch_minutes = (
        mean_batch_seconds * len(loader)
    ) / 60

    return {

        "timed_batches":
            len(batch_times),

        "skipped_batches":
            skipped_batches,

        "mean_batch_seconds":
            float(mean_batch_seconds),

        "median_batch_seconds":
            float(np.median(batch_times)),

        "p95_batch_seconds":
            float(np.percentile(batch_times, 95)),

        "events_per_second":
            total_events / total_seconds,

        "estimated_epoch_minutes":
            float(estimated_epoch_minutes),

        "mean_loss":
            float(np.mean(losses)),

        "mean_pre_length":
            float(np.mean(pre_lengths)),

        "mean_post_length":
            float(np.mean(post_lengths))
    }


# BENCHMARK ONE CONFIGURATION

def benchmark_configuration(
    tau,
    batch_size,
    args,
    time_scale
):

    set_seed(args.seed)

    config = argparse.Namespace(
        context_length=tau,
        batch_size=batch_size,
        lr=args.lr,
        seed=args.seed,
        threads=args.threads
    )

    model = create_model(config)

    if not callable(
        getattr(model, "pretrain_forward", None)
    ):

        raise NotImplementedError(
            "The current model does not implement "
            "pretrain_forward. Wait for model integration."
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    train_loader = create_pretrain_loader(
        "train",
        config,
        time_scale
    )

    val_loader = create_pretrain_loader(
        "validation",
        config,
        time_scale
    )

    print("\n" + "=" * 70)

    print(
        f"Context length: {tau} | "
        f"Batch size: {batch_size}"
    )

    print("=" * 70)

    print("Benchmarking training...", flush=True)

    train_metrics = benchmark_loader(
        model,
        train_loader,
        args.warmup_batches,
        args.timed_batches,
        optimizer=optimizer
    )

    print("Benchmarking validation...", flush=True)

    val_metrics = benchmark_loader(
        model,
        val_loader,
        args.warmup_batches,
        args.timed_batches,
        optimizer=None
    )

    total_epoch_minutes = (
        train_metrics["estimated_epoch_minutes"]
        + val_metrics["estimated_epoch_minutes"]
    )

    result = {

        "context_length": tau,

        "batch_size": batch_size,

        "max_negatives_per_anchor":
            batch_size - 1,

        "trainable_parameters":
            sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            ),

        "estimated_total_epoch_minutes":
            total_epoch_minutes,

        "status": "success"
    }

    result.update({
        f"train_{key}": value
        for key, value in train_metrics.items()
    })

    result.update({
        f"val_{key}": value
        for key, value in val_metrics.items()
    })

    print(
        f"Training batch runtime: "
        f"{train_metrics['mean_batch_seconds']:.4f} sec"
    )

    print(
        f"Training throughput: "
        f"{train_metrics['events_per_second']:.2f} events/sec"
    )

    print(
        f"Estimated training epoch: "
        f"{train_metrics['estimated_epoch_minutes']:.2f} min"
    )

    print(
        f"Estimated validation epoch: "
        f"{val_metrics['estimated_epoch_minutes']:.2f} min"
    )

    print(
        f"Estimated complete epoch: "
        f"{total_epoch_minutes:.2f} min"
    )

    return result


def save_results(results, output_path):

    df = pd.DataFrame(results)

    df.to_csv(
        output_path,
        index=False
    )

    return df


def main():

    args = parse_args()

    if any(b < 2 for b in args.batch_sizes):
        raise ValueError(
            "All batch sizes must be at least two."
        )

    if args.warmup_batches < 0:
        raise ValueError(
            "Warm-up batches cannot be negative."
        )

    if args.timed_batches < 1:
        raise ValueError(
            "Timed batches must be positive."
        )

    if args.threads < 1 or args.lr <= 0:
        raise ValueError(
            "Invalid thread count or learning rate."
        )

    torch.set_num_threads(args.threads)

    set_seed(args.seed)

    check_config = argparse.Namespace(
        context_length=512,
        batch_size=8,
        lr=args.lr,
        seed=args.seed,
        threads=args.threads
    )

    check_model = create_model(check_config)

    if not callable(
        getattr(check_model, "pretrain_forward", None)
    ):

        raise NotImplementedError(
            "Benchmarking requires Benjamin's completed "
            "contrastive model."
        )

    del check_model

    gc.collect()

    time_scale = calculate_time_scale()

    args.output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        args.output_root
        / f"ebcl_benchmark_seed{args.seed}.csv"
    )

    if output_path.exists():

        raise FileExistsError(
            f"Benchmark results already exist: {output_path}. "
            "Rename the existing file before rerunning."
        )

    results = []

    total_start = time.perf_counter()

    print("\nEBCL CONTRASTIVE BENCHMARK")
    print("=" * 70)

    print("Context lengths:", args.contexts)
    print("Batch sizes:", args.batch_sizes)
    print("Warm-up batches:", args.warmup_batches)
    print("Timed batches:", args.timed_batches)
    print("CPU threads:", args.threads)
    print("Time scale:", time_scale)

    for tau in args.contexts:

        for batch_size in args.batch_sizes:

            try:

                result = benchmark_configuration(
                    tau,
                    batch_size,
                    args,
                    time_scale
                )

            except MemoryError:

                result = {
                    "context_length": tau,
                    "batch_size": batch_size,
                    "status": "memory_error"
                }

                print(
                    "Insufficient memory for this configuration."
                )

            except RuntimeError as error:

                message = str(error).lower()

                memory_error = any(
                    phrase in message
                    for phrase in [
                        "out of memory",
                        "can't allocate memory",
                        "not enough memory"
                    ]
                )

                if not memory_error:
                    raise

                result = {
                    "context_length": tau,
                    "batch_size": batch_size,
                    "status": "memory_error"
                }

                print(
                    "Insufficient memory for this configuration."
                )

            results.append(result)

            save_results(
                results,
                output_path
            )

            gc.collect()

    df = pd.DataFrame(results)

    successful = df[
        df["status"] == "success"
    ].copy()

    print("\nBENCHMARK SUMMARY")
    print("=" * 70)

    if not successful.empty:

        columns = [
            "context_length",
            "batch_size",
            "max_negatives_per_anchor",
            "train_mean_batch_seconds",
            "train_events_per_second",
            "estimated_total_epoch_minutes"
        ]

        print(
            successful[columns]
            .round(3)
            .to_string(index=False)
        )

        print("\nFASTEST CONFIGURATION PER CONTEXT")
        print("=" * 70)

        best_indices = (
            successful
            .groupby("context_length")
            ["estimated_total_epoch_minutes"]
            .idxmin()
        )

        print(
            successful.loc[best_indices, columns]
            .round(3)
            .to_string(index=False)
        )

    else:

        print("No successful configurations.")

    total_minutes = (
        time.perf_counter() - total_start
    ) / 60

    print(
        f"\nTotal benchmark runtime: "
        f"{total_minutes:.2f} minutes"
    )

    print("Results saved to:", output_path)


if __name__ == "__main__":

    main()