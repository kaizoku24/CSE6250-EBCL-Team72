import torch
torch.manual_seed(42)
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




# Contrastive pretraining forward-pass test

print("\n--- Contrastive Pretraining Test ---")

pre = synthetic_batch["pre"]

post = [
    {
        "cont": {
            "date": [1, 2, 3],
            "variable": [0, 1, 0],
            "value": [85, 37.5, 90]
        },
        "cat": {
            "date": [2],
            "variable": [2],
            "value": [0]
        }
    },
    {
        "cont": {
            "date": [1, 3],
            "variable": [0, 1],
            "value": [105, 38.2]
        },
        "cat": {
            "date": [2],
            "variable": [2],
            "value": [1]
        }
    }
]

model.eval()

with torch.no_grad():
    output = model.pretrain_forward(pre, post)

pre_norm = output["pre_normalized"]
post_norm = output["post_normalized"]
similarity = output["similarity"]
logits = output["logits"]

print("Pre embedding shape:", pre_norm.shape)
print("Post embedding shape:", post_norm.shape)

print("Pre L2 norms:", pre_norm.norm(dim=1))
print("Post L2 norms:", post_norm.norm(dim=1))

print("Similarity matrix:\n", similarity)
print("Similarity shape:", similarity.shape)

print("Scaled logits:\n", logits)
print("Logits shape:", logits.shape)

# Validate shapes
assert pre_norm.shape == (2, 32)
assert post_norm.shape == (2, 32)
assert similarity.shape == (2, 2)
assert logits.shape == (2, 2)

# Validate L2 normalization
assert torch.allclose(
    pre_norm.norm(dim=1),
    torch.ones_like(pre_norm.norm(dim=1)),
    atol=1e-6
)

assert torch.allclose(
    post_norm.norm(dim=1),
    torch.ones_like(post_norm.norm(dim=1)),
    atol=1e-6
)

# Validate cosine similarity range
assert torch.all(similarity >= -1 - 1e-6)
assert torch.all(similarity <= 1 + 1e-6)

# Validate temperature scaling
assert torch.allclose(
    logits,
    similarity * torch.exp(model.t.weight)
    
)

# Test same-patient masking
patient_ids = ["patient_1", "patient_1"]

with torch.no_grad():
    output = model.pretrain_forward(
        pre, post, patient_id=patient_ids
    )

print("Masked logits:\n", output["logits"])


# Validate numerical stability
assert torch.isfinite(pre_norm).all()
assert torch.isfinite(post_norm).all()
assert torch.isfinite(similarity).all()
assert torch.isfinite(logits).all()


print("All contrastive forward-pass tests passed!")




 #Test symmetric contrastive loss

print("\n--- Contrastive Loss Test ---")

model.eval()

with torch.no_grad():
    unmasked = model.pretrain_forward(pre, post)

    distinct = model.pretrain_forward(
        pre, post,
        patient_id=["patient_1", "patient_2"]
    )

    masked = model.pretrain_forward(
        pre, post,
        patient_id=["patient_1", "patient_1"]
    )

print("Unmasked loss:", unmasked["loss"].item())
print("Distinct patient loss:", distinct["loss"].item())
print("Same patient loss:", masked["loss"].item())

# Verify loss is finite and nonnegative
for output in [unmasked, distinct, masked]:
    assert torch.isfinite(output["loss"])
    assert output["loss"].item() >= 0
    assert output["loss"].ndim == 0

# Distinct patients should produce the same loss
# as the unmasked case
assert torch.allclose(
    unmasked["loss"], distinct["loss"]
)

# Masking all negatives should produce zero loss
assert torch.allclose(
    masked["loss"],
    torch.zeros_like(masked["loss"]),
    atol=1e-6
)

# Verify symmetric loss independently
logits = unmasked["logits"]

expected_loss = (
    -torch.log_softmax(logits, dim=1).diag().mean()
    -torch.log_softmax(logits, dim=0).diag().mean()
) / 2

assert torch.allclose(
    unmasked["loss"], expected_loss
)

print("All contrastive loss tests passed!")



# Test contrastive backpropagation

print("\n--- Contrastive Backpropagation Test ---")

model.train()
model.zero_grad()

output = model.pretrain_forward(
    pre, post,
    patient_id=["patient_1", "patient_2"]
)

loss = output["loss"]
loss.backward()

# Check gradient flow through key components
parameters = {
    "Transformer encoder": next(model.encoder.parameters()),
    "Pre projection": model.pre_projection.weight,
    "Post projection": model.post_projection.weight,
    "Temperature": model.t.weight
}

for name, param in parameters.items():
    assert param.grad is not None, f"{name}: Missing gradient"
    assert torch.isfinite(param.grad).all()
    assert param.grad.norm().item() > 0

    print(f"{name} gradient norm: {param.grad.norm().item():.6f}")

print("All contrastive backpropagation tests passed!")


# Test contrastive training

print("\n--- Contrastive Training Test ---")

patient_ids = ["patient_1", "patient_2"]

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Measure initial loss
model.eval()

with torch.no_grad():
    output = model.pretrain_forward(
        pre, post, patient_id=patient_ids
    )
    initial_loss = output["loss"].item()

print("Initial contrastive loss:", initial_loss)

# Train the model
model.train()

for epoch in range(200):
    optimizer.zero_grad()

    output = model.pretrain_forward(
        pre, post, patient_id=patient_ids
    )

    loss = output["loss"]
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}: Loss = {loss.item():.4f}")

# Evaluate the trained model
model.eval()

with torch.no_grad():
    output = model.pretrain_forward(
        pre, post, patient_id=patient_ids
    )

final_loss = output["loss"].item()
similarity = output["similarity"]

print("Final contrastive loss:", final_loss)
print("Final similarity matrix:\n", similarity)

# Verify learning
assert torch.isfinite(output["loss"])
assert final_loss < initial_loss

# Verify correct matching in both directions
labels = torch.arange(
    similarity.shape[0], device=similarity.device
)

assert torch.equal(similarity.argmax(dim=1), labels)
assert torch.equal(similarity.argmax(dim=0), labels)

print("All contrastive training tests passed!")