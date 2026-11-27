from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from torch.utils.data import Dataset


DEFAULT_DATA_DIR = Path(r"C:\Projects\healthcare-data\processed\sequences")


def calculate_time_scale(data_dir=DEFAULT_DATA_DIR):
    """
    Calculate the standard deviation of relative
    observation times using training data only.
    """

    data_dir = Path(data_dir)

    parquet_file = pq.ParquetFile(
        data_dir / "train.parquet"
    )

    count = 0
    total = 0.0
    total_squared = 0.0

    for batch in parquet_file.iter_batches(
        batch_size=256,
        columns=["pre_date", "post_date"]
    ):

        for sample in batch.to_pylist():

            dates = np.asarray(
                sample["pre_date"]
                + sample["post_date"],
                dtype=np.float64
            )

            count += len(dates)
            total += dates.sum()
            total_squared += np.square(dates).sum()

    mean = total / count

    variance = (
        total_squared / count
        - mean ** 2
    )

    std = np.sqrt(max(variance, 0.0))

    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid timestamp scale.")

    return float(std)


class EBCLDataset(Dataset):
    """
    Event-centered MIMIC-IV dataset for EBCL.

    Each sample represents a mechanical
    ventilation event.
    """

    def __init__(
        self,
        split="train",
        context_length=512,
        mode="pretrain",
        time_scale=None,
        data_dir=DEFAULT_DATA_DIR
    ):

        if split not in [
            "train", "validation", "test"
        ]:
            raise ValueError("Invalid split.")

        if not 16 <= context_length <= 512:
            raise ValueError(
                "Context length must be between 16 and 512."
            )

        if mode not in [
            "pretrain", "supervised"
        ]:
            raise ValueError("Invalid mode.")

        self.split = split
        self.context_length = context_length
        self.mode = mode
        self.data_dir = Path(data_dir)

        if time_scale is None:
            time_scale = calculate_time_scale(
                self.data_dir
            )

        self.time_scale = float(time_scale)

        if (
            not np.isfinite(self.time_scale)
            or self.time_scale <= 0
        ):
            raise ValueError("Invalid time scale.")

        columns = [
            "event_id",
            "subject_id",
            "label",
            "pre_date",
            "pre_variable",
            "pre_value"
        ]

        if mode == "pretrain":
            columns.extend([
                "post_date",
                "post_variable",
                "post_value"
            ])

        self.table = pq.read_table(
            self.data_dir / f"{split}.parquet",
            columns=columns
        )

    def __len__(self):

        return self.table.num_rows

    def _get_side(self, row, side):

        tau = self.context_length

        if side == "pre":
            selection = slice(-tau, None)
        else:
            selection = slice(None, tau)

        dates = np.asarray(
            row[f"{side}_date"][selection],
            dtype=np.float32
        )

        dates = dates / self.time_scale

        variables = row[
            f"{side}_variable"
        ][selection]

        values = row[
            f"{side}_value"
        ][selection]

        return {
            "cont": {
                "date": dates.tolist(),
                "variable": variables,
                "value": values
            },
            "cat": {
                "date": [],
                "variable": [],
                "value": []
            }
        }

    def __getitem__(self, index):

        row = self.table.slice(
            int(index), 1
        ).to_pylist()[0]

        sample = {
            "patient_id": str(row["subject_id"]),
            "record_id": str(row["event_id"]),
            "pre": self._get_side(row, "pre")
        }

        if self.mode == "pretrain":

            sample["post"] = self._get_side(
                row, "post"
            )

        else:

            sample["label"] = int(row["label"])

        return sample


def ebcl_collate(samples):
    """
    Preserve variable-length nested observations.

    Padding is performed by the model.
    """

    return {
        key: [sample[key] for sample in samples]
        for key in samples[0]
    }