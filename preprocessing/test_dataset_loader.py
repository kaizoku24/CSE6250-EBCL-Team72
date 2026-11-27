import numpy as np

from torch.utils.data import DataLoader

from datasets.ebcl_dataset import (
    EBCLDataset,
    calculate_time_scale,
    ebcl_collate
)


time_scale = calculate_time_scale()

print("\nTIMESTAMP SCALING")
print("Training time SD:", time_scale, "hours")


for split in ["train", "validation", "test"]:

    dataset = EBCLDataset(
        split=split,
        context_length=512,
        mode="pretrain",
        time_scale=time_scale
    )

    print(f"\n{split.upper()}")
    print("Number of samples:", len(dataset))

    sample = dataset[0]

    for side in ["pre", "post"]:

        cont = sample[side]["cont"]

        assert (
            len(cont["date"])
            == len(cont["variable"])
            == len(cont["value"])
        )

        assert 16 <= len(cont["date"]) <= 512

        assert np.isfinite(cont["date"]).all()
        assert np.isfinite(cont["value"]).all()

        assert min(cont["variable"]) >= 0
        assert max(cont["variable"]) < 370

        if side == "pre":
            assert max(cont["date"]) < 0
        else:
            assert min(cont["date"]) >= 0

    print(
        "First sample PRE length:",
        len(sample["pre"]["cont"]["date"])
    )

    print(
        "First sample POST length:",
        len(sample["post"]["cont"]["date"])
    )

    del dataset


print("\nCONTEXT LENGTH TEST")

for tau in [32, 64, 128, 256, 512]:

    dataset = EBCLDataset(
        context_length=tau,
        time_scale=time_scale
    )

    sample = dataset[0]

    pre_length = len(
        sample["pre"]["cont"]["date"]
    )

    post_length = len(
        sample["post"]["cont"]["date"]
    )

    assert pre_length <= tau
    assert post_length <= tau

    print(
        f"tau={tau:3d} | "
        f"PRE={pre_length:3d} | "
        f"POST={post_length:3d}"
    )

    del dataset


print("\nPRETRAINING BATCH TEST")

dataset = EBCLDataset(
    context_length=128,
    mode="pretrain",
    time_scale=time_scale
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=ebcl_collate,
    num_workers=0
)

batch = next(iter(loader))

assert len(batch["pre"]) == 8
assert len(batch["post"]) == 8
assert "label" not in batch

print("Batch keys:", list(batch.keys()))
print("Batch size:", len(batch["pre"]))


print("\nSUPERVISED BATCH TEST")

dataset = EBCLDataset(
    context_length=512,
    mode="supervised",
    time_scale=time_scale
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=ebcl_collate,
    num_workers=0
)

batch = next(iter(loader))

assert "pre" in batch
assert "label" in batch
assert "post" not in batch

print("Batch keys:", list(batch.keys()))
print("Batch size:", len(batch["pre"]))

print("\nALL DATASET LOADER TESTS PASSED")