import math

import torch

from training.contrastive_metrics import (
    calculate_contrastive_metrics
)


def main():


    similarity = torch.eye(4)

    metrics = calculate_contrastive_metrics(
        similarity
    )

    assert metrics["retrieval_accuracy"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["positive_similarity"] == 1.0
    assert metrics["negative_similarity"] == 0.0
    assert metrics["similarity_gap"] == 1.0

    print("Test 1: Perfect retrieval passed.")


    similarity = torch.tensor([
        [0.92, 0.13, 0.24, 0.31],
        [0.15, 0.71, 0.82, 0.20],
        [0.21, 0.35, 0.89, 0.12],
        [0.14, 0.26, 0.19, 0.94]
    ])

    metrics = calculate_contrastive_metrics(
        similarity
    )

    assert metrics["pre_to_post_accuracy"] == 0.75
    assert metrics["post_to_pre_accuracy"] == 1.0
    assert metrics["retrieval_accuracy"] == 0.875
    assert metrics["mrr"] == 0.9375

    print("Test 2: Imperfect retrieval passed.")


    similarity = torch.tensor([
        [0.8, 0.2, 0.9],
        [0.1, 0.9, 0.2],
        [0.9, 0.3, 0.8]
    ])

    unmasked = calculate_contrastive_metrics(
        similarity
    )

    masked = calculate_contrastive_metrics(
        similarity,
        patient_ids=["A", "B", "A"]
    )

    assert masked["masked_negative_pairs"] == 2
    assert masked["valid_negative_pairs"] == 4
    assert masked["retrieval_accuracy"] == 1.0

    assert (
        masked["retrieval_accuracy"]
        > unmasked["retrieval_accuracy"]
    )

    print("Test 3: Same-patient masking passed.")


    similarity = torch.eye(4)

    scaled_similarity = similarity * 10.0

    metrics = calculate_contrastive_metrics(
        scaled_similarity,
        logit_scale=10.0
    )

    assert metrics["retrieval_accuracy"] == 1.0

    assert math.isclose(
        metrics["positive_similarity"],
        1.0,
        abs_tol=1e-6
    )

    assert math.isclose(
        metrics["similarity_gap"],
        1.0,
        abs_tol=1e-6
    )

    print("Test 4: Temperature scaling passed.")


    try:

        calculate_contrastive_metrics(
            torch.eye(3),
            patient_ids=["A", "A", "A"]
        )

    except ValueError:

        print("Test 5: Degenerate batch handling passed.")

    else:

        raise AssertionError(
            "Expected ValueError for invalid batch."
        )

    print("\nALL CONTRASTIVE METRIC TESTS PASSED")


if __name__ == "__main__":
    main()