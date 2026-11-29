# MIMIC-IV Preprocessing for EBCL

## 1. Overview

This preprocessing pipeline supports the reproduction of *Event-Based Contrastive Learning for Medical Time Series* (Oufattole et al., 2024).

We focus on mechanical ventilation as the index event and binary three-day ICU length-of-stay prediction as the downstream task. The pipeline converts raw MIMIC-IV clinical records into event-centered PRE and POST sequences suitable for contrastive pretraining and supervised learning.

**References**

- Paper: https://arxiv.org/abs/2312.10308
- Original implementation: https://github.com/mit-ccrg/EBCL
- Dataset: https://physionet.org/content/mimiciv/3.1/

## 2. Data Source

MIMIC-IV version 3.1 is used in this reproduction.

The following tables are used:

| Module | Table | Purpose |
|---|---|---|
| ICU | icustays | ICU admission, discharge and stay duration |
| ICU | procedureevents | Mechanical ventilation events |
| ICU | chartevents | Clinical measurements |
| ICU | d_items | Clinical variable definitions |
| Hospital | patients | Patient information |
| Hospital | admissions | Admission and mortality information |
| Hospital | labevents | Laboratory measurements |
| Hospital | d_labitems | Laboratory variable definitions |

MIMIC-IV data must be obtained independently through PhysioNet by authorized users. **Raw and processed patient-level data are not distributed through this repository.**

## 3. Ventilation Event Definition

Mechanical ventilation onset is identified using procedure item ID 225792.

The event extraction procedure:

1. Identifies invasive ventilation procedure records.
2. Restricts ventilation onset to the corresponding ICU stay.
3. Merges overlapping and contiguous ventilation intervals.
4. Treats intervals separated by positive time gaps as separate ventilation episodes.
5. Uses the beginning of each episode as the index event.

### Initial cohort

| Statistic | Count |
|---|---:|
| Unique patients | 25,848 |
| ICU stays | 29,601 |
| Ventilation events | 32,502 |

## 4. Outcome Definition

The downstream task predicts whether the remaining ICU length of stay following mechanical ventilation onset exceeds 72 hours. Remaining LOS is calculated as the difference between ICU exit time and ventilation onset time.

- Label 1: Remaining ICU LOS exceeds 72 hours.
- Label 0: Remaining ICU LOS is at most 72 hours.

The prediction time is mechanical ventilation onset. Only PRE observations are provided to the downstream classifier.

## 5. Clinical Observation Extraction

Clinical measurements are extracted from chart and laboratory event tables.

Each observation is represented by:

- Patient identifier
- Hospital admission identifier
- ICU stay identifier
- Observation timestamp
- Documentation timestamp
- Clinical variable identifier
- Numerical measurement value
- Measurement unit

Selected chart categories include vital signs, respiratory measurements, cardiovascular measurements, hemodynamics, neurological measurements, pain and sedation, and GI/GU measurements.

### Extracted observations

| Source | Observations | Observed features |
|---|---:|---:|
| Chart events | 44,919,195 | 155 |
| Laboratory events | 11,502,509 | 518 |
| Total | 56,421,704 | 673 |

## 6. Patient-Level Splitting

Patients are assigned to training, validation and testing sets using an approximately 80/10/10 split with random seed 42.

All events belonging to a patient are assigned to the same split.

| Split | Patients | ICU stays | Initial events |
|---|---:|---:|---:|
| Training | 20,678 | 23,702 | 26,076 |
| Validation | 2,585 | 2,919 | 3,184 |
| Testing | 2,585 | 2,980 | 3,242 |

No patient overlap was detected between splits.

## 7. Measurement Cleaning and Normalization

The following preprocessing operations are applied:

1. Retain variables observed in at least 100 distinct training patients.
2. Exclude selected ventilation alarm variables with problematic measurement distributions.
3. Retain observations matching the dominant measurement unit identified in training data.
4. Apply broad variable-specific physiological bounds to selected measurements.
5. Clip measurements using approximate training-set 0.1st and 99.9th percentiles.
6. Remove variables with zero or invalid standard deviation or insufficient patient coverage after cleaning.
7. Standardize continuous measurements using training-set means and standard deviations.
8. Assign consecutive integer feature identifiers.
9. Remove identical output rows.

The resulting feature identifiers range from 0 to 369.

### Cleaned dataset

| Statistic | Value |
|---|---:|
| Observations before cleaning | 56,421,704 |
| Observations after cleaning | 53,858,482 |
| Features before cleaning | 673 |
| Features after cleaning | 370 |
| Invalid numerical values | 0 |

### Cleaned observations by split

| Split | Observations |
|---|---:|
| Training | 43,501,358 |
| Validation | 5,087,981 |
| Testing | 5,269,143 |

## 8. Event-Centered Sequence Construction

For each ventilation event, observations are separated into PRE and POST sequences.

PRE observations must satisfy both conditions:

- Observation time is strictly earlier than ventilation onset.
- Documentation time is strictly earlier than ventilation onset.

POST observations occur at or after ventilation onset.

The documentation-time restriction is a conservative temporal leakage safeguard. The nearest 512 observations on each side are retained in chronological order. Events must contain at least 16 eligible observations on each side. Standardized measurement values are additionally capped between -10 and +10 to limit extreme numerical inputs.

### Final eligible cohort

| Split | Unique patients | Eligible events |
|---|---:|---:|
| Training | 13,962 | 16,803 |
| Validation | 1,722 | 2,030 |
| Testing | 1,746 | 2,102 |
| Total | 17,430 | 20,935 |

Approximately 64.4% of the initial ventilation events remain eligible after sequence construction. No patient overlap exists between the final partitions.

## 9. Timestamp Representation

Observation timestamps are expressed in hours relative to ventilation onset. Relative timestamps are divided by the standard deviation of relative observation times across the saved maximum-context training sequences.

Training timestamp standard deviation: 19.01 hours.

The same scaling constant is used for training, validation, testing and all context-length experiments.

## 10. Context-Length Ablation

The dataset supports maximum context lengths of 32, 64, 128, 256, and 512 observations per side.

Smaller contexts are generated by selecting the last available PRE observations and the first available POST observations from the saved sequences.

The following statistics are calculated using the final training cohort.

| Context length | Full PRE (%) | Full POST (%) | Full both (%) | Mean PRE tokens | Mean POST tokens |
|---:|---:|---:|---:|---:|---:|
| 32 | 85.79 | 99.88 | 85.69 | 30.75 | 31.99 |
| 64 | 55.29 | 99.57 | 54.97 | 53.42 | 63.90 |
| 128 | 36.09 | 98.77 | 35.48 | 80.44 | 127.34 |
| 256 | 27.23 | 95.94 | 26.20 | 120.21 | 252.29 |
| 512 | 19.88 | 73.28 | 17.89 | 179.29 | 469.56 |

The median number of available observations is 71 for PRE and 951 for POST.

This asymmetry is relevant when interpreting the effect of context length on contrastive learning and downstream predictive performance.

## 11. Dataset Interface

The dataset loader is implemented in `datasets/ebcl_dataset.py`.

It supports two modes:

**Contrastive pretraining**

- patient_id
- record_id
- pre
- post

**Supervised learning**

- patient_id
- record_id
- pre
- label

Each PRE or POST sequence contains continuous and categorical observation dictionaries with date, variable and value arrays.

The current reproduction uses continuous measurements only. Categorical arrays are empty.

Variable-length sequences are preserved by a custom collate function. Padding and attention masking are delegated to the model.

### Model input specifications

| Parameter | Value |
|---|---|
| Number of clinical features | 370 |
| Feature ID range | 0–369 |
| Categorical vocabulary | 1 unused placeholder |
| Minimum sequence length | 16 |
| Maximum sequence length | 512 |
| Measurement value cap | ±10 |
| Downstream outcome | Binary remaining ICU LOS |

## 12. Reproducing the Pipeline

Run the following scripts from the repository root in order:

```bash
python preprocessing/inspect_mimic.py
python preprocessing/extract_events.py
python preprocessing/extract_observations.py
python preprocessing/split_patients.py
python preprocessing/inspect_observations.py
python preprocessing/clean_observations.py
python preprocessing/build_sequences.py
python -m preprocessing.test_dataset_loader
```

The scripts use DuckDB, NumPy, pandas, PyArrow, scikit-learn and PyTorch.

Local data paths must be configured before execution. DuckDB is configured with a 3 GB memory limit. Memory-intensive stages use a single processing thread and disable insertion-order preservation.

## 13. Generated Artifacts

The preprocessing pipeline generates the following local artifacts:

| Artifact | Description |
|---|---|
| ventilation_cohort.parquet | Initial ventilation cohort |
| patient_splits.parquet | Patient split assignments |
| ventilation_cohort_split.parquet | Cohort with split assignments |
| chart_observations.parquet | Extracted chart measurements |
| lab_observations.parquet | Extracted laboratory measurements |
| variable_statistics.csv | Training measurement statistics |
| variable_units.csv | Measurement unit statistics |
| clean_observations.parquet | Cleaned and standardized observations |
| feature_map.parquet | Feature identifiers and normalization statistics |
| dominant_units.parquet | Selected measurement units |
| clipping_thresholds.parquet | Training clipping thresholds |
| physiological_bounds.parquet | Selected physiological bounds |
| sequence_work.duckdb | Intermediate disk-backed database |
| sequences/train.parquet | Training event sequences |
| sequences/validation.parquet | Validation event sequences |
| sequences/test.parquet | Testing event sequences |
| sequences/sequence_diagnostics.parquet | Event eligibility diagnostics |
| sequences/context_summary.csv | Context availability statistics |

The final three sequence files occupy approximately 45.36 MB.

Patient-level artifacts must remain in an authorized local data environment and must not be committed to GitHub.

## 14. Validation

The implemented preprocessing and dataset loader checks completed successfully.

Validation includes:

- Patient-level split separation.
- Finite normalized measurement values.
- Valid feature identifier ranges.
- Consistent observation array lengths.
- Chronologically ordered observations.
- Correct PRE and POST timestamp signs.
- Minimum and maximum sequence lengths.
- Binary outcome labels.
- Configurable context lengths.
- Contrastive pretraining batch construction.
- Supervised batch construction without POST information.

Integration testing with the experimental EBCL model has been completed successfully, including supervised and contrastive forward passes, gradient validation, parameter updates, same-patient negative masking, and pretrained encoder transfer.

## 15. Differences from the Original Implementation

This project follows the original EBCL event-centered learning methodology but independently reconstructs the raw MIMIC-IV preprocessing pipeline.

Important differences and uncertainties include:

- The exact original MIMIC-IV feature vocabulary is unverified.
- The original ventilation episode extraction rules are unverified.
- The precise three-day LOS definition and treatment of mortality remain unconfirmed.
- Only continuous observations are used.
- Feature frequency thresholds, measurement unit filtering, physiological bounds and clipping rules are reproduction-specific.
- Conservative documentation-time filtering is applied to PRE observations.
- The exact application of any additional outcome-separation requirement remains unconfirmed.
- Our final eligible cohort is smaller than the published cohort.

These differences may affect absolute predictive performance and should be considered when comparing experimental results with the original paper.

The primary reproduction objective is to compare an EBCL-pretrained Transformer against an equivalent supervised Transformer using the same independently constructed dataset.