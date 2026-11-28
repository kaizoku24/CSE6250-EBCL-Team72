import torch
torch.manual_seed(42)
from torch import nn
from pyhealth.models import BaseModel
from pyhealth.datasets import create_sample_dataset
from model_draft import EBCL
from pyhealth.datasets import get_dataloader
from pyhealth.trainer import Trainer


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






train_loader = get_dataloader(
    sample_dataset,
    batch_size=2,
    shuffle=False
)

trainer = Trainer(
    model=model,
    device="cpu",
    enable_logging=False
)

trainer.train(
    train_dataloader=train_loader,
    epochs=2
)

print("PyHealth Trainer integration passed!")