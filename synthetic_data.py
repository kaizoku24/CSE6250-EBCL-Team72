import torch
from torch import nn
from pyhealth.models import BaseModel
from pyhealth.datasets import create_sample_dataset
from model_draft import EBCL


synthetic_batch = {
    "pre": [
        {
            "cont": {
                "date": [-3.0, -2.0, -1.0],
                "variable": [0, 1, 0],
                "value": [80.0, 37.2, 95.0],
            },
            "cat": {
                "date": [-2.0],
                "variable": [2],
                "value": [0],
            },
        },
        {
            "cont": {
                "date": [-4.0, -1.0],
                "variable": [0, 1],
                "value": [110.0, 38.5],
            },
            "cat": {
                "date": [-3.0],
                "variable": [2],
                "value": [1],
            },
        },
    ],
    "label": [0, 1],
}



samples = [
    {
        "patient_id": str(i),
        "record_id": str(i),
        "pre": observations,
        "label": label,
    }
    for i, (observations, label) in enumerate(
        zip(synthetic_batch["pre"], synthetic_batch["label"])
    )
]

sample_dataset = create_sample_dataset(
    samples=samples,
    input_schema={"pre": "raw"},
    output_schema={"label": "binary"},
)



model = EBCL(
    dataset=sample_dataset,
    n_variable=3,
    n_cat_value=2,
)

model.eval()

with torch.no_grad():
    output = model(**synthetic_batch)

print("Loss:", output["loss"])
print("Predictions:", output["y_prob"])
print("Labels:", output["y_true"])
print("Shape:", output["y_prob"].shape)

assert output["y_prob"].shape == (2, 1)
assert torch.isfinite(output["loss"])


# Enable training mode
model.train()

# Define optimizer
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

# Training loop
for epoch in range(200):

    optimizer.zero_grad()

    output = model(**synthetic_batch)
    loss = output["loss"]

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}: Loss = {loss.item():.4f}")

# Evaluate after training
model.eval()

with torch.no_grad():
    output = model(**synthetic_batch)

print("Final loss:", output["loss"].item())
print("Final predictions:", output["y_prob"])
print("True labels:", output["y_true"])