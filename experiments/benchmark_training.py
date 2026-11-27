import time
import gc

import torch
from torch.utils.data import DataLoader
from pyhealth.datasets import create_sample_dataset

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)

from model_draft import EBCL

SEED = 42
BATCH_SIZES = [8, 16, 32, 64]
CONTEXT_LENGTH = 512
N_VARIABLES = 370

WARMUP_BATCHES = 5
BENCHMARK_BATCHES = 50

torch.manual_seed(SEED)
torch.set_num_threads(2)


# load data

time_scale = calculate_time_scale()

dataset = EBCLDataset(
    split="train",
    context_length=CONTEXT_LENGTH,
    mode="supervised",
    time_scale=time_scale
)

print("Training events:", len(dataset))


metadata_samples = [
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

pyhealth_dataset = create_sample_dataset(
    samples=metadata_samples,
    input_schema={"pre": "raw"},
    output_schema={"label": "binary"}
)


# benchmark

def benchmark(batch_size):

    torch.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=ebcl_collate,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )

    model = EBCL(
        dataset=pyhealth_dataset,
        n_variable=N_VARIABLES,
        n_cat_value=1,
        embed_size=32,
        seq_len=CONTEXT_LENGTH,
        dim_feedforward=128,
        nhead=4,
        num_layers=2,
        dropout=0.5
    ).to("cpu")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=3e-4
    )

    model.train()

    iterator = iter(loader)

    def train_step(batch):

        optimizer.zero_grad(set_to_none=True)

        output = model(**batch)
        loss = output["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss detected")

        loss.backward()
        optimizer.step()

        return loss.item()

    # Warm-up
    for _ in range(WARMUP_BATCHES):
        train_step(next(iterator))

    # Timed training
    losses = []
    samples_processed = 0

    start = time.perf_counter()

    for _ in range(BENCHMARK_BATCHES):

        batch = next(iterator)

        loss = train_step(batch)

        losses.append(loss)
        samples_processed += len(batch["label"])

    elapsed = time.perf_counter() - start

    seconds_per_batch = elapsed / BENCHMARK_BATCHES
    samples_per_second = samples_processed / elapsed

    epoch_minutes = (
        len(dataset) / samples_per_second / 60
    )

    result = {
        "batch_size": batch_size,
        "seconds_per_batch": seconds_per_batch,
        "samples_per_second": samples_per_second,
        "epoch_minutes": epoch_minutes,
        "mean_loss": sum(losses) / len(losses)
    }

    del model, optimizer, loader, iterator
    gc.collect()

    return result



results = []

for batch_size in BATCH_SIZES:

    print("\n" + "=" * 60)
    print(f"BENCHMARKING BATCH SIZE {batch_size}")
    print("=" * 60)

    result = benchmark(batch_size)

    results.append(result)

    print(
        f"Seconds per batch: "
        f"{result['seconds_per_batch']:.4f}"
    )

    print(
        f"Samples per second: "
        f"{result['samples_per_second']:.2f}"
    )

    print(
        f"Estimated minutes per epoch: "
        f"{result['epoch_minutes']:.2f}"
    )

    print(
        f"Mean training loss: "
        f"{result['mean_loss']:.4f}"
    )


# summary

print("\nBENCHMARK SUMMARY")
print("=" * 80)

print(
    f"{'Batch':>8}"
    f"{'Sec/Batch':>15}"
    f"{'Samples/Sec':>15}"
    f"{'Min/Epoch':>15}"
    f"{'Hours/20 Epochs':>20}"
)

for result in results:

    print(
        f"{result['batch_size']:>8}"
        f"{result['seconds_per_batch']:>15.4f}"
        f"{result['samples_per_second']:>15.2f}"
        f"{result['epoch_minutes']:>15.2f}"
        f"{result['epoch_minutes'] * 20 / 60:>20.2f}"
    )

best = max(
    results,
    key=lambda x: x["samples_per_second"]
)

print("\nFastest tested batch size:", best["batch_size"])