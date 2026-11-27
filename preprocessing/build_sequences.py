from pathlib import Path
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tqdm import tqdm

OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")

MAX_OBS = 512
MIN_OBS = 16

Z_CAP = 10.0

BATCH_SIZE = 250

cohort_path = (OUTPUT_DIR / "ventilation_cohort_split.parquet")
observations_path = (OUTPUT_DIR / "clean_observations.parquet")

sequence_dir = OUTPUT_DIR / "sequences"
sequence_dir.mkdir(exist_ok=True)

start_time = time.time()

con = duckdb.connect()

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

temp_dir = OUTPUT_DIR / "duckdb_temp"
temp_dir.mkdir(exist_ok=True)

con.execute(
    f"SET temp_directory = '{temp_dir.as_posix()}'"
)


cohort = pd.read_parquet(cohort_path)

required_columns = [
    "event_id",
    "subject_id",
    "hadm_id",
    "stay_id",
    "event_time",
    "los_label",
    "mortality_label",
    "split"
]

missing = set(required_columns) - set(cohort.columns)

if missing:
    raise ValueError(
        f"Missing cohort columns: {missing}"
    )

cohort["event_time"] = pd.to_datetime(
    cohort["event_time"]
)

assert cohort["event_id"].is_unique
assert cohort["event_time"].notna().all()

print("\nCOHORT SUMMARY")

print("Events:", len(cohort))

print(
    "Patients:",
    cohort["subject_id"].nunique()
)

print(
    "ICU stays:",
    cohort["stay_id"].nunique()
)


database_path = (OUTPUT_DIR / "sequence_work.duckdb")

con.close()

con = duckdb.connect(str(database_path))

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

con.execute(
    f"SET temp_directory = '{temp_dir.as_posix()}'"
)

print(
    "\nORGANIZING OBSERVATIONS",
    flush=True
)

con.execute(f"""
    CREATE OR REPLACE TABLE observations AS

    SELECT
        subject_id,
        hadm_id,
        stay_id,
        observation_time,
        storetime,
        feature_id,
        value,
        split

    FROM read_parquet(
        '{observations_path.as_posix()}'
    )

    ORDER BY
        stay_id,
        observation_time,
        feature_id,
        storetime,
        value
""")

print("Observations organized.")

# define sequence schema

schema = pa.schema([

    ("event_id", pa.string()),

    ("subject_id", pa.int64()),
    ("hadm_id", pa.int64()),
    ("stay_id", pa.int64()),

    ("event_time", pa.timestamp("us")),

    ("split", pa.string()),

    ("label", pa.int8()),
    ("mortality_label", pa.int8()),

    ("pre_count", pa.int32()),
    ("post_count", pa.int32()),

    ("pre_date", pa.list_(pa.float32())),
    ("pre_variable", pa.list_(pa.int32())),
    ("pre_value", pa.list_(pa.float32())),

    ("post_date", pa.list_(pa.float32())),
    ("post_variable", pa.list_(pa.int32())),
    ("post_value", pa.list_(pa.float32()))

])

# extract event-centered sequences

def extract_sequence(event, observations):

    event_time = event.event_time

    # PRE:
    # Measurement and documentation must both precede ventilation onset.

    pre = observations.loc[
        (
            observations["observation_time"]
            < event_time
        )
        &
        (
            observations["storetime"]
            < event_time
        )
    ]

    # POST:
    # Measurements at or after ventilation onset.

    post = observations.loc[
        observations["observation_time"]
        >= event_time
    ]

    n_pre = len(pre)
    n_post = len(post)

    # Require sufficient observations on both sides.

    if n_pre < MIN_OBS or n_post < MIN_OBS:

        return None, n_pre, n_post

    # Keep observations closest to the event.

    pre = pre.tail(MAX_OBS)
    post = post.head(MAX_OBS)

    # Convert absolute timestamps to relative hours.

    pre_date = (
        (
            pre["observation_time"] - event_time
        ).dt.total_seconds() / 3600
    ).to_numpy(dtype=np.float32)

    post_date = (
        (
            post["observation_time"] - event_time
        ).dt.total_seconds() / 3600
    ).to_numpy(dtype=np.float32)

    # Feature identifiers

    pre_variable = pre["feature_id"].to_numpy(
        dtype=np.int32
    )

    post_variable = post["feature_id"].to_numpy(
        dtype=np.int32
    )

    # Apply final numerical safeguard

    pre_value = np.clip(
        pre["value"].to_numpy(dtype=np.float32),
        -Z_CAP,
        Z_CAP
    )

    post_value = np.clip(
        post["value"].to_numpy(dtype=np.float32),
        -Z_CAP,
        Z_CAP
    )

    # Construct event-level sample

    sample = {

        "event_id": str(event.event_id),

        "subject_id": int(event.subject_id),
        "hadm_id": int(event.hadm_id),
        "stay_id": int(event.stay_id),

        "event_time": event_time,

        "split": event.split,

        "label": int(event.los_label),

        "mortality_label": int(
            event.mortality_label
        ),

        "pre_count": n_pre,
        "post_count": n_post,

        "pre_date": pre_date.tolist(),
        "pre_variable": pre_variable.tolist(),
        "pre_value": pre_value.tolist(),

        "post_date": post_date.tolist(),
        "post_variable": post_variable.tolist(),
        "post_value": post_value.tolist()
    }

    return sample, n_pre, n_post

# process ICU stays in batches

stay_ids = sorted(
    cohort["stay_id"].unique()
)

events_by_stay = {
    stay_id: group
    for stay_id, group
    in cohort.groupby("stay_id")
}

splits = [
    "train",
    "validation",
    "test"
]

writers = {}

for split in splits:

    path = sequence_dir / f"{split}.parquet"

    writers[split] = pq.ParquetWriter(
        path,
        schema,
        compression="zstd"
    )

diagnostics = []

retained_events = 0

print(
    "\nBUILDING EVENT SEQUENCES",
    flush=True
)

try:

    for start in tqdm(
        range(0, len(stay_ids), BATCH_SIZE),
        desc="Processing ICU stay batches"
    ):

        batch_stays = stay_ids[
            start:start + BATCH_SIZE
        ]

        batch_ids = pd.DataFrame({
            "stay_id": batch_stays
        })

        con.register(
            "batch_stay_ids",
            batch_ids
        )

        observations = con.execute("""
            SELECT o.*

            FROM observations o

            INNER JOIN batch_stay_ids b
                ON o.stay_id = b.stay_id

            ORDER BY
                o.stay_id,
                o.observation_time,
                o.feature_id,
                o.storetime,
                o.value
        """).df()

        con.unregister("batch_stay_ids")

        observations_by_stay = {
            stay_id: group
            for stay_id, group
            in observations.groupby(
                "stay_id",
                sort=False
            )
        }

        batch_samples = {
            split: []
            for split in splits
        }

        for stay_id in batch_stays:

            stay_events = events_by_stay[stay_id]

            stay_observations = (
                observations_by_stay.get(stay_id)
            )

            for event in stay_events.itertuples(
                index=False
            ):

                if stay_observations is None:

                    sample = None
                    n_pre = 0
                    n_post = 0

                else:

                    sample, n_pre, n_post = (
                        extract_sequence(
                            event,
                            stay_observations
                        )
                    )

                diagnostics.append({

                    "event_id": str(event.event_id),

                    "split": event.split,

                    "label": int(event.los_label),

                    "pre_count": n_pre,

                    "post_count": n_post,

                    "retained": sample is not None

                })

                if sample is not None:

                    batch_samples[
                        event.split
                    ].append(sample)

                    retained_events += 1


        for split in splits:

            if batch_samples[split]:

                table = pa.Table.from_pylist(
                    batch_samples[split],
                    schema=schema
                )

                writers[split].write_table(
                    table
                )

        del observations
        del observations_by_stay
        del batch_samples

finally:

    for writer in writers.values():
        writer.close()

print(
    "\nRetained events:",
    retained_events
)


diagnostics = pd.DataFrame(diagnostics)

diagnostics["insufficient_pre"] = (
    diagnostics["pre_count"] < MIN_OBS
)

diagnostics["insufficient_post"] = (
    diagnostics["post_count"] < MIN_OBS
)

diagnostics["insufficient_both"] = (
    diagnostics["insufficient_pre"]
    &
    diagnostics["insufficient_post"]
)

summary = diagnostics.groupby("split").agg(

    original_events=("event_id", "count"),

    retained_events=("retained", "sum"),

    insufficient_pre=(
        "insufficient_pre", "sum"
    ),

    insufficient_post=(
        "insufficient_post", "sum"
    ),

    insufficient_both=(
        "insufficient_both", "sum"
    )

)

summary["retention_pct"] = (

    100 * summary["retained_events"]

    / summary["original_events"]

)

print("\nSEQUENCE ELIGIBILITY SUMMARY")
print("=" * 100)

print(
    summary.round(2).to_string()
)

retained = diagnostics.loc[
    diagnostics["retained"]
].copy()

print("\nRETAINED EVENT OUTCOME DISTRIBUTION")

print(
    retained.groupby("split")["label"]
    .mean()
    .mul(100)
    .round(2)
    .to_string()
)

print("\nAVAILABLE OBSERVATIONS PER EVENT")

print(
    retained[
        ["pre_count", "post_count"]
    ].describe(
        percentiles=[
            0.10,
            0.25,
            0.50,
            0.75,
            0.90
        ]
    ).round(2).to_string()
)

diagnostics.to_parquet(
    sequence_dir / "sequence_diagnostics.parquet",
    index=False
)

# context length availability

context_summary = []

for tau in [32, 64, 128, 256, 512]:

    full_pre = (
        retained["pre_count"] >= tau
    )

    full_post = (
        retained["post_count"] >= tau
    )

    full_both = full_pre & full_post

    context_summary.append({

        "tau": tau,

        "full_pre_pct": (
            100 * full_pre.mean()
        ),

        "full_post_pct": (
            100 * full_post.mean()
        ),

        "full_both_pct": (
            100 * full_both.mean()
        ),

        "mean_pre_tokens": (
            retained["pre_count"]
            .clip(upper=tau)
            .mean()
        ),

        "mean_post_tokens": (
            retained["post_count"]
            .clip(upper=tau)
            .mean()
        )

    })

context_summary = pd.DataFrame(
    context_summary
)

print("\nCONTEXT LENGTH AVAILABILITY")
print("=" * 100)

print(
    context_summary.round(2)
    .to_string(index=False)
)

context_summary.to_csv(
    sequence_dir / "context_summary.csv",
    index=False
)

# validate saved sequences

feature_map = pd.read_parquet(
    OUTPUT_DIR / "feature_map.parquet"
)

n_features = len(feature_map)

print("\nVALIDATING SEQUENCE FILES")

for split in splits:

    path = sequence_dir / f"{split}.parquet"

    parquet_file = pq.ParquetFile(path)

    checked = 0

    for batch in parquet_file.iter_batches(
        batch_size=256
    ):

        for sample in batch.to_pylist():

            assert sample["split"] == split

            for side in ["pre", "post"]:

                dates = np.asarray(
                    sample[f"{side}_date"]
                )

                variables = np.asarray(
                    sample[f"{side}_variable"]
                )

                values = np.asarray(
                    sample[f"{side}_value"]
                )

                assert (
                    len(dates)
                    == len(variables)
                    == len(values)
                )

                assert (
                    MIN_OBS <= len(dates)
                    <= MAX_OBS
                )

                assert np.isfinite(dates).all()
                assert np.isfinite(values).all()

                assert (variables >= 0).all()

                assert (
                    variables < n_features
                ).all()

                assert (
                    np.abs(values) <= Z_CAP
                ).all()

                assert (
                    np.diff(dates) >= 0
                ).all()

                if side == "pre":

                    assert (dates < 0).all()

                else:

                    assert (dates >= 0).all()

            assert sample["label"] in [0, 1]

            checked += 1

    print(
        f"{split}: "
        f"{checked:,} valid sequences | "
        f"{path.stat().st_size / 1024**2:.2f} MB"
    )

print(
    "\nTotal processing time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

con.close()

print("\nSEQUENCE CONSTRUCTION COMPLETE")