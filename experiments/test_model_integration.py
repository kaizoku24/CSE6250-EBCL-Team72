import time

import torch
from torch.utils.data import DataLoader
from pyhealth.datasets import create_sample_dataset

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)

from model_draft import EBCL


torch.manual_seed(42)
torch.set_num_threads(2)

BATCH_SIZE = 8
CONTEXT_LENGTH = 512
N_VARIABLES = 370


time_scale = calculate_time_scale()

dataset = EBCLDataset(
    split="train",
    context_length=CONTEXT_LENGTH,
    mode="supervised",
    time_scale=time_scale
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=ebcl_collate,
    num_workers=0
)

batch = next(iter(loader))

print("Training samples:", len(dataset))
print("Batch size:", len(batch["label"]))
print("Batch keys:", list(batch.keys()))

print("\nPRE sequence lengths:")

for i, sample in enumerate(batch["pre"]):
    print(
        f"Sample {i + 1}: "
        f"{len(sample['cont']['date'])} observations"
    )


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



print("\nINITIALIZING MODEL")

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
)

model = model.to("cpu")

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)


# FORWARD PASS

print("\nTESTING FORWARD PASS")

model.train()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=3e-4
)

optimizer.zero_grad()

start = time.perf_counter()

output = model(**batch)

forward_time = time.perf_counter() - start

loss = output["loss"]

assert torch.isfinite(loss).all()
assert torch.isfinite(output["y_prob"]).all()
assert torch.isfinite(output["logit"]).all()

assert output["y_prob"].numel() == BATCH_SIZE
assert output["y_true"].numel() == BATCH_SIZE

print("Loss:", loss.item())
print("Probability shape:", output["y_prob"].shape)
print("Logit shape:", output["logit"].shape)
print(f"Forward time: {forward_time:.4f} seconds")


# BACKWARD PASS

print("\nTESTING BACKWARD PASS")

start = time.perf_counter()

loss.backward()

backward_time = time.perf_counter() - start

gradient_count = 0
gradient_squared_sum = 0.0

for name, param in model.named_parameters():

    if param.grad is not None:

        assert torch.isfinite(param.grad).all(), (
            f"Invalid gradient in {name}"
        )

        gradient_count += 1

        gradient_squared_sum += (
            param.grad.detach().norm().item() ** 2
        )

gradient_norm = gradient_squared_sum ** 0.5

assert gradient_count > 0
assert gradient_norm > 0

print("Parameters with gradients:", gradient_count)
print("Total gradient norm:", gradient_norm)
print(f"Backward time: {backward_time:.4f} seconds")


# OPTIMIZER UPDATE

before_update = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
    if param.requires_grad
}

optimizer.step()

changed_parameters = 0

for name, param in model.named_parameters():

    assert torch.isfinite(param).all()

    if name in before_update:

        if not torch.equal(
            before_update[name],
            param.detach()
        ):
            changed_parameters += 1

assert changed_parameters > 0

print("Parameter tensors updated:", changed_parameters)



print("\n" + "=" * 60)
print("ALL REAL-DATA INTEGRATION TESTS PASSED")
print("=" * 60)

print(f"Forward time: {forward_time:.4f} seconds")
print(f"Backward time: {backward_time:.4f} seconds")

print(
    f"Combined time: "
    f"{forward_time + backward_time:.4f} seconds"
)