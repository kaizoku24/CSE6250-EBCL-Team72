import argparse
import time

import torch

from torch.utils.data import DataLoader

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)

from training.train_supervised import (
    create_model,
    set_seed
)

from training.finetune_ebcl import transfer_encoder


def main():

    set_seed(42)
    torch.set_num_threads(2)

    args = argparse.Namespace(
        context_length=128,
        batch_size=8,
        seed=42,
        threads=2,
        lr=3e-4
    )

    time_scale = calculate_time_scale()

    dataset = EBCLDataset(
        split="train",
        context_length=args.context_length,
        mode="pretrain",
        time_scale=time_scale
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=ebcl_collate,
        num_workers=0,
        generator=torch.Generator().manual_seed(42)
    )

    batch = next(iter(loader))

    assert "label" not in batch

    print("\nDATASET")
    print("=" * 60)

    print("Training events:", len(dataset))
    print("Batch keys:", list(batch.keys()))
    print("Batch size:", len(batch["pre"]))

    print("\nPRE and POST sequence lengths:")

    for i, (pre, post) in enumerate(
        zip(batch["pre"], batch["post"])
    ):

        print(
            f"Sample {i + 1}: "
            f"PRE={len(pre['cont']['date'])}, "
            f"POST={len(post['cont']['date'])}"
        )

    model = create_model(args)

    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    print("\nMODEL")
    print("=" * 60)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )


    print("\nCONTRASTIVE FORWARD PASS")
    print("=" * 60)

    optimizer.zero_grad(set_to_none=True)

    start = time.perf_counter()

    output = model.pretrain_forward(
        pre=batch["pre"],
        post=batch["post"],
        patient_id=batch["patient_id"]
    )

    forward_time = time.perf_counter() - start

    loss = output["loss"]
    similarity = output["similarity"]

    print("Contrastive loss:", loss.item())
    print("Similarity shape:", similarity.shape)

    print(
        "Similarity range:",
        similarity.min().item(),
        similarity.max().item()
    )

    print(
        "Mean positive similarity:",
        similarity.diag().mean().item()
    )

    print(
        f"Forward time: {forward_time:.4f} seconds"
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0

    assert similarity.shape == (
        args.batch_size,
        args.batch_size
    )

    assert torch.isfinite(similarity).all()

    assert similarity.min() >= -1.00001
    assert similarity.max() <= 1.00001


    print("\nCONTRASTIVE BACKWARD PASS")
    print("=" * 60)

    start = time.perf_counter()

    loss.backward()

    backward_time = time.perf_counter() - start

    gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }

    for name, gradient in gradients.items():

        assert torch.isfinite(gradient).all(), (
            f"Invalid gradient: {name}"
        )

    gradient_norm = sum(
        gradient.norm().item() ** 2
        for gradient in gradients.values()
    ) ** 0.5

    print("Parameters with gradients:", len(gradients))
    print("Total gradient norm:", gradient_norm)

    print(
        f"Backward time: {backward_time:.4f} seconds"
    )

    assert gradient_norm > 0

    required_gradients = [
        "date_embedder.weight",
        "cont_value_embedder.weight",
        "variable_embedder.weight",
        "encoder.layers.0.self_attn.in_proj_weight",
        "attention.weight",
        "pre_projection.weight",
        "post_projection.weight",
        "t.weight"
    ]

    for name in required_gradients:

        assert name in gradients, (
            f"Missing gradient: {name}"
        )

        print(
            f"{name}: "
            f"{gradients[name].norm().item():.6f}"
        )


    assert model.classifier.weight.grad is None
    assert model.classifier.bias.grad is None

    print("Classifier correctly excluded from pretraining.")

    # OPTIMIZER STEP

    optimizer.step()

    updated = [
        name
        for name, parameter in model.named_parameters()
        if not torch.equal(
            parameter.detach(),
            initial_parameters[name]
        )
    ]

    print("\nOPTIMIZER STEP")
    print("=" * 60)

    print("Parameter tensors updated:", len(updated))

    assert "pre_projection.weight" in updated
    assert "post_projection.weight" in updated
    assert "classifier.weight" not in updated
    assert "classifier.bias" not in updated

    # SAME-PATIENT MASKING

    print("\nSAME-PATIENT MASKING")
    print("=" * 60)

    model.eval()

    with torch.no_grad():

        unique_ids = [
            str(i)
            for i in range(args.batch_size)
        ]

        repeated_ids = unique_ids.copy()
        repeated_ids[1] = repeated_ids[0]

        unmasked = model.pretrain_forward(
            batch["pre"],
            batch["post"],
            patient_id=unique_ids
        )

        masked = model.pretrain_forward(
            batch["pre"],
            batch["post"],
            patient_id=repeated_ids
        )

    print("Unmasked loss:", unmasked["loss"].item())
    print("Masked loss:", masked["loss"].item())

    assert torch.isfinite(masked["loss"])

    assert masked["loss"].item() <= (
        unmasked["loss"].item() + 1e-6
    )

    print("Same-patient masking passed.")

    print("\nENCODER TRANSFER TEST")
    print("=" * 60)

    target_model = create_model(args)

    target_before = {
        name: parameter.detach().clone()
        for name, parameter in target_model.named_parameters()
    }

    checkpoint = {
        "model_state_dict": model.state_dict()
    }

    transferred = transfer_encoder(
        target_model,
        checkpoint
    )

    assert len(transferred) > 0

    for name, parameter in target_model.named_parameters():

        if name.startswith((
            "classifier.",
            "pre_projection.",
            "post_projection.",
            "t."
        )):

            assert torch.equal(
                parameter.detach(),
                target_before[name]
            ), f"Unexpected transfer: {name}"

    # Verify that the transferred encoder produces
    # identical representations.

    target_model.eval()

    with torch.no_grad():

        source_embedding = model.encode(batch["pre"])

        target_embedding = target_model.encode(
            batch["pre"]
        )

    assert torch.allclose(
        source_embedding,
        target_embedding,
        atol=1e-6,
        rtol=1e-5
    )

    print("Encoder representations match.")
    print("Encoder weight transfer passed.")

    print("\n" + "=" * 60)
    print("ALL EBCL INTEGRATION TESTS PASSED")
    print("=" * 60)

    print(
        f"Forward time: {forward_time:.4f} seconds"
    )

    print(
        f"Backward time: {backward_time:.4f} seconds"
    )

    print(
        f"Combined time: "
        f"{forward_time + backward_time:.4f} seconds"
    )


if __name__ == "__main__":
    main()