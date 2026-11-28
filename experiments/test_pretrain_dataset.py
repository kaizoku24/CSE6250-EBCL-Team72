import time
from collections import Counter

import numpy as np
import torch

from torch.utils.data import DataLoader

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)

SEED = 42

CONTEXT_LENGTHS = [32, 64, 128, 256, 512]
SPLITS = ["train", "validation", "test"]

N_VARIABLES = 370
MIN_OBSERVATIONS = 16

BATCH_SIZES = [8, 16, 32, 64]
N_BATCHES = 100

torch.manual_seed(SEED)


# VALIDATE INDIVIDUAL OBSERVATION SEQUENCES


def validate_sequence(sequence, side, context_length):

    cont = sequence["cont"]
    cat = sequence["cat"]

    dates = np.asarray(cont["date"], dtype=float)
    variables = np.asarray(cont["variable"])
    values = np.asarray(cont["value"], dtype=float)

    n = len(dates)

    # matching lengths
    assert len(variables) == n
    assert len(values) == n

    # preprocessing rules
    assert MIN_OBSERVATIONS <= n <= context_length
    assert np.isfinite(dates).all()
    assert np.isfinite(values).all()
    assert np.isfinite(variables).all()
    assert np.all(variables == variables.astype(int))
    assert np.all(variables >= 0)
    assert np.all(variables < N_VARIABLES)

    # chronologically ordered
    assert np.all(np.diff(dates) >= 0)

    # dates are relative to the ventilation event
    if side == "pre":
        assert np.all(dates < 0), "Invalid PRE timestamp"

    elif side == "post":
        assert np.all(dates >= 0), "Invalid POST timestamp"

    else:
        raise ValueError(f"Unknown sequence type: {side}")

    assert np.all(np.abs(values) <= 10.00001)

    assert len(cat["date"]) == 0
    assert len(cat["variable"]) == 0
    assert len(cat["value"]) == 0

    return n


# VALIDATE INDIVIDUAL SAMPLES

def validate_sample(sample, context_length):

    expected_keys = {
        "patient_id",
        "record_id",
        "pre",
        "post"
    }

    assert set(sample.keys()) == expected_keys

    # Downstream labels must not be supplied during pretraining.
    assert "label" not in sample

    assert isinstance(sample["patient_id"], str)
    assert isinstance(sample["record_id"], str)

    pre_length = validate_sequence(
        sample["pre"],
        side="pre",
        context_length=context_length
    )

    post_length = validate_sequence(
        sample["post"],
        side="post",
        context_length=context_length
    )

    return pre_length, post_length


# VALIDATE COMPLETE DATASET

def validate_dataset(dataset, context_length):

    pre_lengths = []
    post_lengths = []

    patient_ids = set()
    record_ids = set()

    for i in range(len(dataset)):

        sample = dataset[i]

        pre_length, post_length = validate_sample(
            sample,
            context_length
        )

        pre_lengths.append(pre_length)
        post_lengths.append(post_length)

        patient_ids.add(sample["patient_id"])

        record_id = sample["record_id"]

        assert record_id not in record_ids, (
            "Duplicate event identifier"
        )

        record_ids.add(record_id)

    pre_lengths = np.asarray(pre_lengths)
    post_lengths = np.asarray(post_lengths)

    return {
        "events": len(dataset),
        "patients": len(patient_ids),

        "pre_min": int(pre_lengths.min()),
        "pre_max": int(pre_lengths.max()),
        "pre_mean": float(pre_lengths.mean()),
        "pre_median": float(np.median(pre_lengths)),

        "post_min": int(post_lengths.min()),
        "post_max": int(post_lengths.max()),
        "post_mean": float(post_lengths.mean()),
        "post_median": float(np.median(post_lengths)),

        "full_pre_pct": float(
            100 * np.mean(pre_lengths == context_length)
        ),

        "full_post_pct": float(
            100 * np.mean(post_lengths == context_length)
        ),

        "full_both_pct": float(
            100 * np.mean(
                (pre_lengths == context_length)
                & (post_lengths == context_length)
            )
        ),

        "patient_ids": patient_ids,
        "record_ids": record_ids
    }



def validate_truncation(full_sample, short_sample, tau):

    assert full_sample["patient_id"] == short_sample["patient_id"]
    assert full_sample["record_id"] == short_sample["record_id"]

    for field in ["date", "variable", "value"]:

        # PRE must retain observations closest to the event.
        expected_pre = full_sample["pre"]["cont"][field][-tau:]

        actual_pre = short_sample["pre"]["cont"][field]

        np.testing.assert_array_equal(
            expected_pre,
            actual_pre
        )

        # POST must retain observations closest to the event.
        expected_post = full_sample["post"]["cont"][field][:tau]

        actual_post = short_sample["post"]["cont"][field]

        np.testing.assert_array_equal(
            expected_post,
            actual_post
        )


# CHECK SAME-PATIENT NEGATIVES

def inspect_batch_duplicates(dataset, batch_size):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=ebcl_collate,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )

    batches_checked = 0
    batches_with_duplicates = 0

    same_patient_pairs = 0
    total_negative_pairs = 0

    for batch in loader:

        expected_keys = {
            "patient_id",
            "record_id",
            "pre",
            "post"
        }

        assert set(batch.keys()) == expected_keys

        ids = batch["patient_id"]
        n = len(ids)

        assert len(batch["pre"]) == n
        assert len(batch["post"]) == n
        assert len(batch["record_id"]) == n

        counts = Counter(ids)

        if any(count > 1 for count in counts.values()):
            batches_with_duplicates += 1

        # Count ordered off-diagonal same-patient pairs.
        same_patient_pairs += sum(
            count * (count - 1)
            for count in counts.values()
        )

        total_negative_pairs += n * (n - 1)

        batches_checked += 1

        if batches_checked >= N_BATCHES:
            break

    return {
        "batch_size": batch_size,
        "batches_checked": batches_checked,

        "batches_with_duplicates":
            batches_with_duplicates,

        "duplicate_batch_pct":
            100 * batches_with_duplicates / batches_checked,

        "same_patient_pairs":
            same_patient_pairs,

        "total_negative_pairs":
            total_negative_pairs,

        "same_patient_pair_pct":
            100 * same_patient_pairs / total_negative_pairs
    }



def main():

    start = time.perf_counter()

    time_scale = calculate_time_scale()

    print("Time scale:", time_scale)
    print("\nVALIDATING TRAINING CONTEXT LENGTHS")
    print("=" * 70)

    full_dataset = EBCLDataset(
        split="train",
        context_length=512,
        mode="pretrain",
        time_scale=time_scale
    )

    reference = validate_dataset(full_dataset, 512)

    results = []

    for tau in CONTEXT_LENGTHS:

        if tau == 512:

            dataset = full_dataset
            result = reference

        else:

            dataset = EBCLDataset(
                split="train",
                context_length=tau,
                mode="pretrain",
                time_scale=time_scale
            )

            result = validate_dataset(dataset, tau)

        assert result["events"] == reference["events"]

        assert result["patient_ids"] == reference["patient_ids"]

        assert result["record_ids"] == reference["record_ids"]

        if tau != 512:

            for i in range(len(dataset)):

                validate_truncation(
                    full_dataset[i],
                    dataset[i],
                    tau
                )

        results.append({
            "tau": tau,
            **result
        })

        print(f"\nContext length: {tau}")
        print("Events:", result["events"])
        print("Patients:", result["patients"])

        print(
            f"PRE: min={result['pre_min']}, "
            f"max={result['pre_max']}, "
            f"mean={result['pre_mean']:.2f}"
        )

        print(
            f"POST: min={result['post_min']}, "
            f"max={result['post_max']}, "
            f"mean={result['post_mean']:.2f}"
        )

        print("All checks passed.")

        del dataset


    print("\nCONTEXT AVAILABILITY SUMMARY")
    print("=" * 80)

    print(
        f"{'Tau':>6}"
        f"{'Mean PRE':>12}"
        f"{'Mean POST':>12}"
        f"{'Full PRE %':>14}"
        f"{'Full POST %':>14}"
        f"{'Full Both %':>14}"
    )

    for result in results:

        print(
            f"{result['tau']:>6}"
            f"{result['pre_mean']:>12.2f}"
            f"{result['post_mean']:>12.2f}"
            f"{result['full_pre_pct']:>14.2f}"
            f"{result['full_post_pct']:>14.2f}"
            f"{result['full_both_pct']:>14.2f}"
        )

    print("\nVALIDATING PATIENT-LEVEL SPLITS")
    print("=" * 70)

    split_results = {
        "train": reference
    }

    for split in ["validation", "test"]:

        dataset = EBCLDataset(
            split=split,
            context_length=512,
            mode="pretrain",
            time_scale=time_scale
        )

        split_results[split] = validate_dataset(
            dataset,
            512
        )

        del dataset

    for split in SPLITS:

        result = split_results[split]

        print(
            f"{split}: "
            f"{result['events']} events, "
            f"{result['patients']} patients"
        )

    for i, split_a in enumerate(SPLITS):

        for split_b in SPLITS[i + 1:]:

            overlap = (
                split_results[split_a]["patient_ids"]
                & split_results[split_b]["patient_ids"]
            )

            assert len(overlap) == 0

            event_overlap = (
                split_results[split_a]["record_ids"]
                & split_results[split_b]["record_ids"]
            )

            assert len(event_overlap) == 0

            print(
                f"{split_a} vs {split_b}: "
                f"{len(overlap)} overlapping patients"
            )


    print("\nSAME-PATIENT NEGATIVE ANALYSIS")
    print("=" * 70)

    for batch_size in BATCH_SIZES:

        result = inspect_batch_duplicates(
            full_dataset,
            batch_size
        )

        print(f"\nBatch size: {batch_size}")

        print(
            "Batches checked:",
            result["batches_checked"]
        )

        print(
            "Batches with repeated patients:",
            result["batches_with_duplicates"]
        )

        print(
            f"Duplicate batch percentage: "
            f"{result['duplicate_batch_pct']:.4f}%"
        )

        print(
            "Same-patient negative pairs:",
            result["same_patient_pairs"]
        )

        print(
            f"Same-patient negative percentage: "
            f"{result['same_patient_pair_pct']:.6f}%"
        )

    elapsed = (time.perf_counter() - start) / 60

    print("\n" + "=" * 70)
    print("ALL CONTRASTIVE DATASET TESTS PASSED")
    print("=" * 70)

    print(f"Total runtime: {elapsed:.2f} minutes")


if __name__ == "__main__":
    main()