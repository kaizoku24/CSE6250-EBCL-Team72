import math

import torch


@torch.no_grad()
def calculate_contrastive_metrics(
    similarity,
    patient_ids=None,
    logit_scale=None
):
    """
    Calculate bidirectional contrastive retrieval metrics.

    Args:
        similarity:
            Square similarity matrix of shape (B, B).
            Rows represent PRE embeddings and columns
            represent POST embeddings.

        patient_ids:
            Optional list of patient identifiers.
            Off-diagonal pairs belonging to the same
            patient are excluded from retrieval metrics.

        logit_scale:
            Optional positive multiplier applied to cosine
            similarities by the contrastive model.
            Supply the actual multiplier, not its logarithm.

    Returns:
        Dictionary containing contrastive retrieval metrics.
    """

    similarity = similarity.detach().float()

    if similarity.ndim != 2:
        raise ValueError("Similarity must be a matrix.")

    batch_size = similarity.shape[0]

    if similarity.shape[1] != batch_size:
        raise ValueError("Similarity matrix must be square.")

    if batch_size < 2:
        raise ValueError("Batch size must be at least two.")

    device = similarity.device

    targets = torch.arange(
        batch_size,
        device=device
    )

    diagonal_mask = torch.eye(
        batch_size,
        dtype=torch.bool,
        device=device
    )

    valid_mask = torch.ones_like(
        similarity,
        dtype=torch.bool
    )

    if patient_ids is not None:

        if len(patient_ids) != batch_size:
            raise ValueError(
                "Number of patient IDs must match batch size."
            )

        same_patient_mask = torch.tensor(
            [
                [a == b for b in patient_ids]
                for a in patient_ids
            ],
            dtype=torch.bool,
            device=device
        )

        valid_mask = (
            ~same_patient_mask | diagonal_mask
        )

    negative_mask = valid_mask & ~diagonal_mask
    valid_pre = negative_mask.any(dim=1)
    valid_post = negative_mask.any(dim=0)

    if not valid_pre.any() or not valid_post.any():
        raise ValueError(
            "Batch contains no valid negative pairs."
        )

    if not torch.isfinite(similarity[valid_mask]).all():
        raise ValueError(
            "Valid similarities contain non-finite values."
        )

    masked_similarity = similarity.masked_fill(
        ~valid_mask,
        float("-inf")
    )

    # Top-1 retrieval accuracy

    pre_predictions = masked_similarity.argmax(dim=1)
    post_predictions = masked_similarity.argmax(dim=0)

    pre_accuracy = (
        (pre_predictions == targets)[valid_pre]
        .float()
        .mean()
        .item()
    )

    post_accuracy = (
        (post_predictions == targets)[valid_post]
        .float()
        .mean()
        .item()
    )

    mean_accuracy = (
        pre_accuracy + post_accuracy
    ) / 2

    # Mean reciprocal rank

    positive_scores = similarity.diagonal()

    # Conservative tie handling: tied negatives are ranked ahead of the positive

    pre_ranks = 1 + (
        (masked_similarity >= positive_scores[:, None])
        & negative_mask
    ).sum(dim=1)

    post_ranks = 1 + (
        (masked_similarity >= positive_scores[None, :])
        & negative_mask
    ).sum(dim=0)

    pre_mrr = (
        1.0 / pre_ranks[valid_pre].float()
    ).mean().item()

    post_mrr = (
        1.0 / post_ranks[valid_post].float()
    ).mean().item()

    mean_mrr = (pre_mrr + post_mrr) / 2

    #Positive and negative similarity

    # Convert scaled logits back to cosine similarity when the model's multiplier is available

    scores = similarity

    if logit_scale is not None:

        scale = float(logit_scale)

        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Logit scale must be finite and positive."
            )

        scores = similarity / scale

    positive_similarity = (
        scores.diagonal().mean().item()
    )

    negative_similarity = (
        scores[negative_mask].mean().item()
    )

    similarity_gap = (
        positive_similarity - negative_similarity
    )

    # Return metrics

    return {
        "pre_to_post_accuracy": pre_accuracy,
        "post_to_pre_accuracy": post_accuracy,
        "retrieval_accuracy": mean_accuracy,

        "pre_to_post_mrr": pre_mrr,
        "post_to_pre_mrr": post_mrr,
        "mrr": mean_mrr,

        "positive_similarity": positive_similarity,
        "negative_similarity": negative_similarity,
        "similarity_gap": similarity_gap,

        "batch_size": batch_size,

        "valid_negative_pairs":
            int(negative_mask.sum().item()),

        "masked_negative_pairs":
            int((~valid_mask).sum().item()),

        "valid_pre_anchors":
            int(valid_pre.sum().item()),

        "valid_post_anchors":
            int(valid_post.sum().item())
    }