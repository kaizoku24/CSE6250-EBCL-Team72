# Event-Based Contrastive Learning for Medical Time Series

## CSE 6250: Big Data in Healthcare - Fall 2026

Georgia Institute of Technology | Team 72

### Project Overview

This project reproduces and extends the methodology introduced in
[Event-Based Contrastive Learning for Medical Time Series](https://arxiv.org/abs/2312.10308)
(Oufattole et al., 2024).

Event-Based Contrastive Learning (EBCL) is a self-supervised learning framework that learns representations of irregularly sampled medical time series by matching clinical observations occurring before and after significant medical events. Our reproduction focuses on mechanical ventilation onset in MIMIC-IV and predicts whether a patient's remaining ICU length of stay exceeds 72 hours.

The project has three primary objectives:

1. Reproduce the predictive benefit of EBCL pretraining relative to a
   supervised Transformer trained from random initialization.
2. Investigate how pretraining context length affects representation
   learning, downstream predictive performance and computational cost.
3. Implement EBCL using PyHealth's model interface to support reusable
   medical time-series representation learning.


## 1. Original Paper

**Title:** Event-Based Contrastive Learning for Medical Time Series

**Authors:** Nassim Oufattole, Hyewon Jeong, Matthew McDermott, Aparna Balagopalan, Bryan Jangeesingh, Marzyeh Ghassemi, and Collin Stultz.

**Publication:** Machine Learning for Healthcare, 2024.

- [Paper](https://arxiv.org/abs/2312.10308)
- [Original implementation](https://github.com/mit-ccrg/EBCL)

### Published Benchmark

For the mechanical ventilation length-of-stay prediction task, the original paper reports:

| Model | AUROC | AUPRC |
|---|---:|---:|
| Supervised Transformer | 0.8055 | 0.7962 |
| EBCL | 0.8136 | 0.8096 |

The published improvements are 0.81 percentage points in AUROC and 1.34 percentage points in AUPRC. Our objective is to investigate whether these improvements can be directionally reproduced using an independently constructed cohort.


## 2. Hypotheses

- EBCL-pretrained models will outperform the supervised baseline in
  downstream AUROC.
- Longer pretraining contexts will improve PRE–POST matching.
- Downstream predictive improvements will exhibit diminishing returns
  as pretraining context length increases.
- Intermediate context lengths may provide a better trade-off between
  predictive performance and computational cost.

## 3. Dataset

This project uses
[MIMIC-IV version 3.1](https://physionet.org/content/mimiciv/3.1/).

MIMIC-IV contains deidentified electronic health records, including hospital admissions, ICU stays, clinical measurements, laboratory measurements and medical procedures.

### Data Sources

| Module | Table | Purpose |
|---|---|---|
| ICU | icustays | ICU admission and discharge timestamps |
| ICU | procedureevents | Mechanical ventilation events |
| ICU | chartevents | Clinical observations |
| ICU | d_items | Clinical variable definitions |
| Hospital | patients | Patient information |
| Hospital | admissions | Hospital admission information |
| Hospital | labevents | Laboratory measurements |
| Hospital | d_labitems | Laboratory variable definitions |

### Data Access and Privacy

MIMIC-IV is a credentialed-access dataset. Users must independently obtain authorization through PhysioNet, complete the required training and agree to the applicable data
use agreement.

This repository does not distribute:

- Raw MIMIC-IV records.
- Processed patient-level datasets.
- Patient identifiers or individual clinical observations.
- Patient-level predictions or learned representations.
- Trained model checkpoints.

Only source code, synthetic testing examples, aggregate experimental
statistics and aggregate visualizations are included.

## 4. Cohort Construction

### 4.1 Index Event

Mechanical ventilation onset is identified using procedure item ID 225792. Overlapping and contiguous ventilation intervals are merged into individual episodes. Intervals separated by positive time gaps are treated as separate episodes. The beginning of each episode serves as the index event.

### Initial Cohort

| Statistic | Count |
|---|---:|
| Unique patients | 25,848 |
| ICU stays | 29,601 |
| Ventilation events | 32,502 |

### 4.2 Downstream Outcome

The downstream task is binary remaining ICU length-of-stay prediction.

Remaining LOS is calculated as:

$$
LOS_{\mathrm{remaining}}
=
t_{\mathrm{ICU\ exit}}-t_{\mathrm{ventilation\ onset}}
$$

The outcome is defined as:

$$
y_i=\mathbb{1}(LOS_{\mathrm{remaining},i}>72\text{ hours})
$$

A positive label indicates that the patient remains in the ICU for more than 72 hours after mechanical ventilation onset. A negative label indicates that the remaining ICU stay is at most 72 hours. A shorter ICU stay does not necessarily indicate recovery because ICU exit may also occur following death. Only PRE observations are supplied to the downstream classifier.

## 5. Preprocessing

Detailed documentation is available in
[preprocessing/README.md](preprocessing/README.md).

Numerical observations are extracted from chart and laboratory records associated with eligible ICU stays.

| Source | Observations | Features |
|---|---:|---:|
| Chart events | 44,919,195 | 155 |
| Laboratory events | 11,502,509 | 518 |
| Total | 56,421,704 | 673 |

The cleaning pipeline applies:

1. Minimum training-patient frequency filtering.
2. Exclusion of selected problematic ventilation alarm variables.
3. Dominant measurement-unit filtering.
4. Broad variable-specific physiological bounds.
5. Clipping at training-set 0.1st and 99.9th percentiles.
6. Removal of variables with invalid or zero standard deviation.
7. Training-set standardization.
8. Consecutive feature identifier assignment.
9. Duplicate observation removal.

Continuous measurements are standardized using:

$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}
$$

All learned preprocessing statistics are estimated using training data only and subsequently applied to validation and testing data.

| Statistic | Before cleaning | After cleaning |
|---|---:|---:|
| Observations | 56,421,704 | 53,858,482 |
| Clinical features | 673 | 370 |

The resulting clinical feature identifiers range from 0 to 369.

| Split | Unique patients | Events | Positive label prevalence |
|---|---:|---:|---:|
| Training | 13,962 | 16,803 | 51.97% |
| Validation | 1,722 | 2,030 | 51.67% |
| Testing | 1,746 | 2,102 | 52.38% |
| Total | 17,430 | 20,935 | Approximately 52% |

Approximately 64.4% of the initially extracted ventilation events remain eligible after sequence construction. The requirement for sufficient PRE and POST observations introduces
a potential cohort-selection effect.

## 6. Model Architecture

The experimental EBCL implementation is contained in `model_draft.py`. The model subclasses PyHealth's `BaseModel` and uses a shared Transformer encoder to process irregular medical time series.

Each observation is represented by a timestamp, clinical variable identifier and measurement value.

For a continuous observation:

$$
e_i
=
E_{\mathrm{time}}(t_i)
+
E_{\mathrm{variable}}(v_i)
+
E_{\mathrm{value}}(x_i)
$$

The embedding components are learned jointly. The model supports separate continuous and categorical observation interfaces, although the current MIMIC-IV reproduction uses continuous observations only.


| Hyperparameter | Value |
|---|---:|
| Clinical variables | 370 |
| Categorical vocabulary | 1 unused placeholder |
| Embedding dimension | 32 |
| Transformer layers | 2 |
| Attention heads | 4 |
| Feedforward dimension | 128 |
| Projection dimension | 32 |
| Dropout | 0.5 |
| Maximum supported context | 512 |
| Minimum eligible sequence length | 16 |

PRE and POST sequences are encoded using the shared Transformer.

$$
h_i^{pre}=f_\theta(X_i^{pre})
$$

$$
h_i^{post}=f_\theta(X_i^{post})
$$

Separate projection layers transform the representations, followed by L2 normalization.

$$
z_i^{pre}=
\frac{g_{pre}(h_i^{pre})}
{\|g_{pre}(h_i^{pre})\|_2}
$$

$$
z_i^{post}=
\frac{g_{post}(h_i^{post})}
{\|g_{post}(h_i^{post})\|_2}
$$

For a batch of size B, define the cosine similarity matrix:

$$
S_{ij}=(z_i^{pre})^\top z_j^{post}
$$

Matching PRE and POST sequences from the same event form positive pairs. Other eligible event pairs form negatives. Off-diagonal pairs belonging to the same patient are masked to avoid treating them as negatives. The similarity scores are scaled using a learned positive inverse temperature.

$$
L_{ij}=\frac{S_{ij}}{T}
$$

The symmetric contrastive objective is:

$$
\mathcal{L}_{pre\rightarrow post}
=
-\frac{1}{B}
\sum_{i=1}^{B}
\log
\frac{\exp(L_{ii})}
{\sum_{j\in A_i}\exp(L_{ij})}
$$

$$
\mathcal{L}_{post\rightarrow pre}
=
-\frac{1}{B}
\sum_{i=1}^{B}
\log
\frac{\exp(L_{ii})}
{\sum_{j\in A_i}\exp(L_{ji})}
$$

where the eligible candidate set includes the positive pair and negatives from different patients.

The final loss is:

$$
\mathcal{L}_{EBCL}
=
\frac{
\mathcal{L}_{pre\rightarrow post}
+
\mathcal{L}_{post\rightarrow pre}
}{2}
$$


The experimental downstream model uses the pooled PRE representation and a linear binary classification head.

$$
\hat{y}_i=\sigma(w_c^\top h_i^{pre}+b_c)
$$

The supervised objective is binary cross-entropy:

$$
\mathcal{L}_{BCE}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\left[
y_i\log(\hat{y}_i)
+
(1-y_i)\log(1-\hat{y}_i)
\right]
$$


## 7. Experimental Design

Four models are evaluated.

| Model | Pretraining context | Downstream context |
|---|---:|---:|
| Supervised Transformer | None | 512 |
| EBCL-32 | 32 | 512 |
| EBCL-128 | 128 | 512 |
| EBCL-512 | 512 | 512 |

### Training Configuration

| Parameter | Pretraining | Downstream training |
|---|---:|---:|
| Batch size | 16 | 8 |
| Epoch budget | 10 | 10 |
| Learning rate | 0.0003 | 0.0003 |
| Optimizer | Adam | Adam |
| Random seed | 42 | 42 |
| Early stopping patience | 3 | 5 |
| CPU threads | 2 | 2 |

All reported models completed 10 epochs in their respective stages. Pretraining checkpoints are selected using minimum validation contrastive loss. Downstream checkpoints are selected using maximum validation AUROC. Test data are reserved for final evaluation. The contrastive data loaders drop incomplete batches. Consequently, each pretraining epoch uses 16,800 training events and 2,016 validation events.

## 8. Evaluation Metrics

### Downstream Prediction

- AUROC: ability to rank positive outcomes above negative outcomes.
- AUPRC: precision-recall performance, implemented using average
  precision.
- Accuracy: proportion of correctly classified events at a
  probability threshold of 0.5.
- Binary cross-entropy: probabilistic classification loss.

AUROC is the primary downstream evaluation metric.

### Contrastive Representation Learning

- Contrastive loss.
- PRE-to-POST retrieval accuracy.
- POST-to-PRE retrieval accuracy.
- Mean bidirectional retrieval accuracy.
- Mean reciprocal rank (MRR).
- Mean positive-pair cosine similarity.
- Mean eligible negative-pair cosine similarity.
- Positive-negative similarity gap.
- Learned temperature and inverse temperature.



## 9. Experimental Results

Complete aggregate results are available in
[results/model_comparison.csv](results/model_comparison.csv).

| Model | AUROC | AUPRC | Accuracy | BCE loss |
|---|---:|---:|---:|---:|
| Supervised Transformer | 0.7960 | 0.7923 | 0.7217 | 0.5625 |
| EBCL-32 | 0.8019 | 0.7906 | 0.7232 | 0.5613 |
| EBCL-128 | **0.8024** | 0.7975 | **0.7256** | 0.5618 |
| EBCL-512 | 0.7985 | **0.7976** | 0.7232 | **0.5594** |

![Validation performance](results/figures/validation_comparison.png)

EBCL-128 achieves the highest validation AUROC, improving upon the supervised baseline by approximately 0.64 percentage points. All EBCL variants improve validation AUROC, although EBCL-32 does not improve validation average precision.

| Model | AUROC | AUPRC | Accuracy | BCE loss |
|---|---:|---:|---:|---:|
| Supervised Transformer | 0.8017 | 0.8086 | 0.7284 | 0.5567 |
| EBCL-32 | 0.8039 | 0.8074 | 0.7322 | 0.5532 |
| EBCL-128 | 0.8040 | 0.8071 | 0.7331 | 0.5554 |
| EBCL-512 | **0.8050** | **0.8114** | **0.7360** | **0.5500** |

![Test performance](results/figures/test_comparison.png)


EBCL-512 achieves the highest observed test AUROC and AUPRC. However, EBCL-128 is the preferred configuration according to the predefined validation AUROC selection criterion.

### Comparison with Published Results

| Experiment | Baseline AUROC | EBCL AUROC | Improvement |
|---|---:|---:|---:|
| Original paper | 0.8055 | 0.8136 | +0.81 pp |
| Our reproduction, EBCL-512 | 0.8017 | 0.8050 | +0.33 pp |

| Experiment | Baseline AUPRC | EBCL AUPRC | Improvement |
|---|---:|---:|---:|
| Original paper | 0.7962 | 0.8096 | +1.34 pp |
| Our reproduction, EBCL-512 | 0.8086 | 0.8114 | +0.28 pp |

The reproduction demonstrates improvements in the same direction as the original paper, although the observed gains are smaller.


## 10. Context-Length Ablation

| Maximum context | Mean PRE | Mean POST | Full PRE | Full POST | Full both |
|---:|---:|---:|---:|---:|---:|
| 32 | 30.75 | 31.99 | 85.79% | 99.88% | 85.69% |
| 64 | 53.42 | 63.90 | 55.29% | 99.57% | 54.97% |
| 128 | 80.44 | 127.34 | 36.09% | 98.77% | 35.48% |
| 256 | 120.21 | 252.29 | 27.23% | 95.94% | 26.20% |
| 512 | 179.29 | 469.56 | 19.88% | 73.28% | 17.89% |

![Context availability](results/figures/context_availability.png)

Context availability is examined at five lengths, but model training
is performed only at 32, 128 and 512.


![Context-length ablation](results/figures/context_ablation.png)

Increasing pretraining context length does not monotonically improve validation AUROC.

EBCL-128 achieves the highest validation AUROC, whereas EBCL-512 achieves the highest observed test AUROC.

## 11. Contrastive Learning Analysis

### Contrastive Loss

![Pretraining curves](results/figures/pretraining_curves.png)

All three EBCL variants exhibit decreasing training and validation contrastive loss over the 10-epoch training period.

Longer contexts achieve lower final validation contrastive loss.

| Context | Final validation loss |
|---:|---:|
| 32 | 1.4813 |
| 128 | 0.9346 |
| 512 | 0.6823 |

### Retrieval Accuracy

![Contrastive retrieval](results/figures/contrastive_retrieval.png)

| Context | PRE-to-POST | POST-to-PRE | Mean retrieval |
|---:|---:|---:|---:|
| 32 | 46.28% | 46.92% | 46.60% |
| 128 | 68.15% | 67.21% | 67.68% |
| 512 | 78.57% | 78.82% | 78.70% |

Increasing context length substantially improves the model's ability to identify matching PRE and POST sequences. The improvement in contrastive retrieval is considerably larger than the corresponding improvement in downstream AUROC.

### Positive and Negative Similarity

![Pair similarities](results/figures/contrastive_pair_similarity.png)

![Similarity gap](results/figures/contrastive_similarity_gap.png)

| Context | Positive cosine | Negative cosine | Similarity gap |
|---:|---:|---:|---:|
| 32 | 0.7068 | 0.0502 | 0.6566 |
| 128 | 0.7684 | 0.0603 | 0.7081 |
| 512 | 0.8025 | 0.0772 | 0.7253 |

Positive pairs have substantially greater average cosine similarity than eligible negative pairs. The average similarity gap does not increase monotonically throughout training, even when retrieval accuracy improves.

## 12. Downstream Learning Dynamics

![Fine-tuning curves](results/figures/finetuning_curves.png)

All pretrained models achieve higher validation AUROC than the supervised baseline after the first downstream training epoch.

| Model | First-epoch validation AUROC | Best epoch |
|---|---:|---:|
| Supervised Transformer | 0.7712 | 9 |
| EBCL-32 | 0.7767 | 6 |
| EBCL-128 | 0.7852 | 6 |
| EBCL-512 | 0.7828 | 6 |

The pretrained models reach their best observed validation AUROC earlier within the fixed downstream training budget. This is consistent with the hypothesis that contrastive pretraining provides a useful initialization.

## 13. Computational Cost

All reported experiments were conducted using CPU-based training.

| Model | Pretraining (min) | Downstream (min) | Total (min) |
|---|---:|---:|---:|
| Supervised Transformer | 0.00 | 123.03 | 123.03 |
| EBCL-32 | 9.22 | 157.29 | 166.51 |
| EBCL-128 | 24.48 | 116.84 | 141.32 |
| EBCL-512 | 270.56 | 110.93 | 381.50 |

![Computational cost](results/figures/computational_cost.png)

### Performance-Cost Trade-off

![Performance versus cost](results/figures/performance_vs_cost.png)

Relative to EBCL-512, EBCL-128:

- Reduces pretraining time by approximately 90.95%.
- Reduces total recorded training time by approximately 62.96%.
- Achieves higher validation AUROC.
- Achieves test AUROC within approximately 0.103 percentage points.

Among the tested EBCL configurations, EBCL-128 provides the strongest observed trade-off between validation AUROC and computational cost.

## 14. PyHealth Contribution

The project implements EBCL using PyHealth's model abstraction.

The implementation supports:

- PyHealth BaseModel integration.
- Continuous and categorical observation interfaces.
- Irregular medical time-series embeddings.
- Variable-length sequence handling.
- Dynamic padding and attention masking.
- Shared Transformer encoding.
- Learned attention pooling.
- Event-based contrastive pretraining.
- Same-patient negative masking.
- Learned contrastive temperature.
- Supervised binary prediction.
- Pretrained representation transfer.

### Experimental and Contribution Versions

The experimental implementation associated with the reported results is preserved at commit `764537c` and tag `ebcl-reproduction-v1`. The experimental downstream classifier uses a linear prediction head directly on the pooled Transformer representation.

A subsequent model-development revision introduces an additional PRE projection, ReLU activation and dropout before classification, more closely aligning the downstream head with the original EBCL architecture. **That revision is not the architecture used to generate the
experimental results reported in this README.**


## 15. Repository Structure

```text
CSE6250-EBCL-Team72/
|
|-- preprocessing/
|   |-- README.md
|   |-- inspect_mimic.py
|   |-- extract_events.py
|   |-- extract_observations.py
|   |-- split_patients.py
|   |-- inspect_observations.py
|   |-- clean_observations.py
|   |-- build_sequences.py
|   `-- test_dataset_loader.py
|
|-- datasets/
|   |-- __init__.py
|   `-- ebcl_dataset.py
|
|-- training/
|   |-- train_supervised.py
|   |-- train_ebcl.py
|   |-- finetune_ebcl.py
|   `-- contrastive_metrics.py
|
|-- experiments/
|   |-- benchmark_training.py
|   |-- benchmark_ebcl.py
|   |-- context_ablation.py
|   |-- evaluate_supervised.py
|   |-- compare_results.py
|   |-- plot_training_history.py
|   |-- test_model_integration.py
|   |-- test_pretrain_dataset.py
|   |-- test_contrastive_metrics.py
|   `-- test_ebcl_integration.py
|
|-- results/
|   |-- model_comparison.csv
|   |-- context_availability.csv
|   |-- training_histories/
|   `-- figures/
|
|-- model_draft.py
|-- synthetic_data.py
|-- test_pyhealth_integration.py
|-- environment.yml
|-- requirements-model.txt
|-- .gitignore
`-- README.md
```

---

## 16. Reproduction Instructions

### Clone the Repository

```bash
git clone https://github.com/kaizoku24/CSE6250-EBCL-Team72.git
cd CSE6250-EBCL-Team72
git checkout experiments
```

### Environment Setup

The original preprocessing environment is defined in
`environment.yml` and uses Python 3.10.

```bash
conda env create -f environment.yml
conda activate ebcl
```

The final model experiments use a separate Python 3.12 environment.

```bash
conda create -n ebcl-model python=3.12 -y
conda activate ebcl-model
```

The recorded model environment is provided in
`requirements-model.txt`.

For CPU-based installation:

```bash
python -m pip install -r requirements-model.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### Local Data Configuration

Authorized users must independently download MIMIC-IV version 3.1.

The original experimental directory layout was:

```text
C:/Projects/
|-- CSE6250-EBCL-Team72/
`-- healthcare-data/
    |-- mimiciv/
    |   `-- mimic-iv-3.1/
    |       |-- hosp/
    |       `-- icu/
    |-- processed/
    |   `-- sequences/
    `-- experiments/
```

Configure the local input and output paths in the preprocessing and dataset scripts before execution.

### Preprocessing

Run the following commands from the repository root:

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

Use an environment containing PyTorch when running the dataset loader validation.

The final preprocessing outputs are:

```text
processed/sequences/train.parquet
processed/sequences/validation.parquet
processed/sequences/test.parquet
```

### Integration Tests

Activate the model environment:

```bash
conda activate ebcl-model
```

Run the synthetic tests:

```bash
python synthetic_data.py
python test_pyhealth_integration.py
python -m experiments.test_contrastive_metrics
```

With the processed MIMIC-IV data available locally, run:

```bash
python -m experiments.test_model_integration
python -m experiments.test_pretrain_dataset
python -m experiments.test_ebcl_integration
```

### Supervised Baseline

```bash
python -m training.train_supervised --context-length 512 --batch-size 8 --epochs 10 --lr 0.0003 --seed 42 --threads 2
```

The baseline is trained without contrastive pretraining.

The best checkpoint is selected using validation AUROC.

###  Context-Length Ablation

The automated experiment manager supports contrastive pretraining and downstream fine-tuning across multiple context lengths.

```bash
python -m experiments.context_ablation --contexts 32 128 512 --pretrain-batch-size 16 --downstream-batch-size 8 --pretrain-epochs 10 --finetune-epochs 10 --downstream-context 512 --seed 42 --threads 2 --stage both
```


### Final Evaluation

Use the evaluation script to evaluate each saved best downstream
checkpoint on the held-out test partition.

Inspect the available arguments:

```bash
python -m experiments.evaluate_supervised --help
```

Evaluate the supervised baseline and all three EBCL configurations using the same test dataset.

### Aggregate Results and Figures

After the experiments and final evaluations are complete:

```bash
python -m experiments.compare_results --contexts 32 128 512 --pretrain-batch-size 16 --downstream-context 512 --seed 42
```

This generates aggregate comparison tables and experimental figures from the locally saved training histories and evaluation outputs. The published aggregate results can also be inspected directly without access to MIMIC-IV:

- [Model comparison](results/model_comparison.csv)
- [Context availability](results/context_availability.csv)
- [Training histories](results/training_histories/)
- [Experimental figures](results/figures/)


## 17. Limitations

### Independent Cohort Construction

The exact original MIMIC-IV feature vocabulary, ventilation episode definition and outcome construction could not be fully verified. Our independently constructed cohort is smaller than the published cohort.

### Architectural Differences

The experimental downstream classification head differs from the projection-based architecture in the subsequent model-development revision.

### Single Random Seed

All reported experiments use seed 42. The results do not establish statistical significance or quantify variability across independent training runs.

### Computational Constraints

Experiments were conducted on CPU hardware with a limited training budget. The original paper's broader hyperparameter search and longer training schedules were not reproduced.

### Context Definition

Context length measures the number of observations rather than a fixed temporal duration. Patients with different monitoring frequencies may therefore have different temporal coverage for the same maximum context length.

### Cohort Selection

Requiring at least 16 observations on both sides of the index event excludes a substantial portion of the initially extracted events.This may introduce selection bias toward patients with more available clinical observations.

### Generalizability

The reproduction examines one clinical index event and one downstream prediction task.
The findings may not generalize to other interventions, clinical outcomes or healthcare datasets.

### Runtime Comparability

Training runtimes were recorded under ordinary local CPU usage rather than a controlled hardware benchmarking environment.



## References

1. Oufattole, N., Jeong, H., McDermott, M., Balagopalan, A.,
   Jangeesingh, B., Ghassemi, M., and Stultz, C. (2024).
   Event-Based Contrastive Learning for Medical Time Series.
   Machine Learning for Healthcare.
   https://arxiv.org/abs/2312.10308

2. Original EBCL implementation.
   https://github.com/mit-ccrg/EBCL

3. MIMIC-IV, version 3.1. PhysioNet.
   https://physionet.org/content/mimiciv/3.1/

4. PyHealth.
   https://github.com/sunlabuiuc/PyHealth

5. Vaswani, A., et al. (2017).
   Attention Is All You Need.
   https://arxiv.org/abs/1706.03762

6. Radford, A., et al. (2021).
   Learning Transferable Visual Models From Natural Language
   Supervision.
   https://arxiv.org/abs/2103.00020


## Contributors

CSE 6250: Big Data in Healthcare — Team 72

- kjamil3
- bbachrach3

Georgia Institute of Technology, Fall 2026.