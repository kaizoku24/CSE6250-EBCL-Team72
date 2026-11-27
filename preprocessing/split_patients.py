from pathlib import Path
import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split


OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")
SEED = 42
cohort = pd.read_parquet(OUTPUT_DIR / "ventilation_cohort.parquet")

#identify unique patients

patients = sorted(cohort["subject_id"].unique())
print("Total unique patients:", len(patients))

#patient-level split

train_patients, remaining_patients = train_test_split(
    patients,
    test_size=0.20,
    random_state=SEED
)

val_patients, test_patients = train_test_split(
    remaining_patients,
    test_size=0.50,
    random_state=SEED
)

#patient overlap

train_set = set(train_patients)
val_set = set(val_patients)
test_set = set(test_patients)

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

assert (
    train_set | val_set | test_set
) == set(patients)

print("\nNo patient overlap detected.")

#assign split labels

split_map = {}

for patient in train_patients:
    split_map[patient] = "train"

for patient in val_patients:
    split_map[patient] = "validation"

for patient in test_patients:
    split_map[patient] = "test"

cohort["split"] = cohort["subject_id"].map(
    split_map
)

assert cohort["split"].notna().all()


summary = cohort.groupby("split").agg(
    patients=("subject_id", "nunique"),
    icu_stays=("stay_id", "nunique"),
    events=("event_id", "count"),
    positive_los_pct=("los_label", "mean"),
    mortality_pct=("mortality_label", "mean")
)

summary["positive_los_pct"] *= 100
summary["mortality_pct"] *= 100

print("\nPATIENT SPLIT SUMMARY")
print("=" * 80)

print(summary.round(2).to_string())

#save split assignments

patient_splits = pd.DataFrame({
    "subject_id": list(split_map.keys()),
    "split": list(split_map.values())
})

patient_splits.to_parquet(
    OUTPUT_DIR / "patient_splits.parquet",
    index=False
)

cohort.to_parquet(
    OUTPUT_DIR / "ventilation_cohort_split.parquet",
    index=False
)

print("\nPatient split files saved.")