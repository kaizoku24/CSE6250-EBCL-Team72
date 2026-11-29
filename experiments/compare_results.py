import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_ROOT = Path(
    r"C:\Projects\healthcare-data\experiments"
)

CONTEXTS = [32, 64, 128, 256, 512]

# Visualization palette
COLORS = {
    "supervised": "#64748B",
    "ebcl": "#0D9488",
    "paper": "#E9A23B",
    "pre": "#4C78A8",
    "post": "#0D9488",
    "auroc": "#4C78A8",
    "auprc": "#E07B39"
}

CONTEXT_COLORS = {
    32: "#4C78A8",
    64: "#72B7B2",
    128: "#54A24B",
    256: "#E9A23B",
    512: "#B279A2"
}

# Published results for mechanical ventilation,
# three-day ICU length-of-stay prediction.
PAPER_RESULTS = [
    {
        "model": "Paper: Supervised Transformer",
        "source": "Paper",
        "pretrain_context": np.nan,
        "test_auroc": 0.8055,
        "test_auprc": 0.7962
    },
    {
        "model": "Paper: EBCL",
        "source": "Paper",
        "pretrain_context": np.nan,
        "test_auroc": 0.8136,
        "test_auprc": 0.8096
    }
]

# Observed training-set statistics from
# experiments/test_pretrain_dataset.py.
CONTEXT_AVAILABILITY = pd.DataFrame({
    "context": [32, 64, 128, 256, 512],

    "mean_pre": [
        30.75, 53.42, 80.44, 120.21, 179.29
    ],

    "mean_post": [
        31.99, 63.90, 127.34, 252.29, 469.56
    ],

    "full_pre_pct": [
        85.79, 55.29, 36.09, 27.23, 19.88
    ],

    "full_post_pct": [
        99.88, 99.57, 98.77, 95.94, 73.28
    ],

    "full_both_pct": [
        85.69, 54.97, 35.48, 26.20, 17.89
    ]
})


def parse_args():

    parser = argparse.ArgumentParser(
        description="Compare supervised and EBCL results"
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT
    )

    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        choices=CONTEXTS,
        default=CONTEXTS
    )

    parser.add_argument(
        "--pretrain-batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--downstream-context",
        type=int,
        default=512
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    return parser.parse_args()


# ============================================================
# 2. PLOT STYLE
# ============================================================

def configure_plots():

    plt.rcParams.update({

        "figure.figsize": (10, 6),

        "figure.facecolor": "white",

        "axes.facecolor": "white",

        "axes.spines.top": False,

        "axes.spines.right": False,

        "axes.titleweight": "bold",

        "axes.titlesize": 15,

        "axes.labelsize": 12,

        "xtick.labelsize": 10,

        "ytick.labelsize": 10,

        "legend.fontsize": 10,

        "axes.grid": True,

        "grid.alpha": 0.20,

        "axes.axisbelow": True
    })


def save_figure(fig, output_dir, filename):

    path = output_dir / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", path)


# ============================================================
# 3. READ EXPERIMENT RESULTS
# ============================================================

def read_history(path):

    if not path.exists():
        return None

    df = pd.read_csv(path)

    if df.empty:
        return None

    return df


def get_best_epoch(history, metric, maximize=True):

    if history is None:
        return None

    if metric not in history.columns:
        raise KeyError(
            f"Metric {metric} not found in history."
        )

    valid = history.dropna(subset=[metric])

    if valid.empty:
        return None

    if maximize:
        index = valid[metric].idxmax()
    else:
        index = valid[metric].idxmin()

    return valid.loc[index]


def get_total_minutes(history):

    if history is None:
        return np.nan

    if "epoch_minutes" not in history.columns:
        return np.nan

    return history["epoch_minutes"].sum()


def read_evaluation_metrics(run_dir, split):

    path = run_dir / f"{split}_metrics.csv"

    if not path.exists():
        return {}

    df = pd.read_csv(path)

    if df.empty:
        return {}

    if len(df) != 1:
        raise ValueError(
            f"Expected one metrics row in {path}"
        )

    row = df.iloc[0]

    metrics = {}

    for metric in [
        "auroc",
        "auprc",
        "accuracy",
        "loss"
    ]:

        if metric in row.index:

            metrics[f"{split}_{metric}"] = float(
                row[metric]
            )

    return metrics


# ============================================================
# 4. SUPERVISED BASELINE
# ============================================================

def collect_supervised_results(args):

    run_dir = args.output_root / (
        f"supervised_tau{args.downstream_context}"
        f"_seed{args.seed}"
    )

    history = read_history(
        run_dir / "training_history.csv"
    )

    if history is None:

        print(
            "Supervised training history not found:",
            run_dir
        )

        return None, None

    best = get_best_epoch(
        history,
        "val_auroc",
        maximize=True
    )

    if best is None:
        return None, history

    row = {

        "model": "Supervised Transformer",

        "source": "Ours",

        "pretrain_context": np.nan,

        "downstream_context":
            args.downstream_context,

        "seed": args.seed,

        "best_finetune_epoch":
            int(best["epoch"]),

        "finetune_epochs":
            int(history["epoch"].max()),

        "val_auroc":
            float(best["val_auroc"]),

        "val_auprc":
            float(best["val_auprc"]),

        "val_accuracy":
            float(best["val_accuracy"]),

        "val_loss":
            float(best["val_loss"]),

        "pretrain_minutes": 0.0,

        "finetune_minutes":
            get_total_minutes(history),

        "total_minutes":
            get_total_minutes(history),

        "status": "supervised_results_available"
    }

    row.update(
        read_evaluation_metrics(
            run_dir,
            "validation"
        )
    )



    # Use independently evaluated validation metrics when available
    for metric in [
        "auroc", "auprc", "accuracy", "loss"
    ]:

        key = f"validation_{metric}"

        if key in row:
            row[f"val_{metric}"] = row.pop(key)

    row.update(
        read_evaluation_metrics(
            run_dir,
            "test"
        )
    )

    return row, history


# ============================================================
# 5. EBCL RESULTS
# ============================================================

def collect_ebcl_results(tau, args):

    pretrain_dir = args.output_root / (
        f"ebcl_pretrain_tau{tau}"
        f"_bs{args.pretrain_batch_size}"
        f"_seed{args.seed}"
    )

    finetune_dir = args.output_root / (
        f"ebcl_finetune"
        f"_pretau{tau}"
        f"_prebs{args.pretrain_batch_size}"
        f"_preseed{args.seed}"
        f"_downtau{args.downstream_context}"
        f"_seed{args.seed}"
    )

    pretrain_history = read_history(
        pretrain_dir / "training_history.csv"
    )

    finetune_history = read_history(
        finetune_dir / "training_history.csv"
    )

    row = {

        "model": f"EBCL-{tau}",

        "source": "Ours",

        "pretrain_context": tau,

        "downstream_context":
            args.downstream_context,

        "seed": args.seed,

        "status": "not_started"
    }

    # --------------------------------------------------------
    # Contrastive pretraining
    # --------------------------------------------------------

    if pretrain_history is not None:

        best_pretrain = get_best_epoch(
            pretrain_history,
            "val_loss",
            maximize=False
        )

        if best_pretrain is not None:

            row.update({

                "status":
                    "pretraining_results_available",

                "pretrain_epochs":
                    int(
                        pretrain_history["epoch"].max()
                    ),

                "best_pretrain_epoch":
                    int(best_pretrain["epoch"]),

                "best_pretrain_val_loss":
                    float(best_pretrain["val_loss"]),

                "pretrain_minutes":
                    get_total_minutes(pretrain_history)
            })

            for metric in [
                "val_retrieval_accuracy",
                "val_pre_to_post_accuracy",
                "val_post_to_pre_accuracy",
                "val_mrr",
                "val_positive_similarity",
                "val_negative_similarity",
                "val_similarity_gap",
                "val_temperature",
                "val_logit_scale"
            ]:
                if metric in best_pretrain.index:
                    row[f"pretrain_{metric}"] = float(
                        best_pretrain[metric]
                    )

    # --------------------------------------------------------
    # Supervised fine-tuning
    # --------------------------------------------------------

    if finetune_history is not None:

        best_finetune = get_best_epoch(
            finetune_history,
            "val_auroc",
            maximize=True
        )

        if best_finetune is not None:

            row.update({

                "status":
                    "finetuning_results_available",

                "finetune_epochs":
                    int(
                        finetune_history["epoch"].max()
                    ),

                "best_finetune_epoch":
                    int(best_finetune["epoch"]),

                "val_auroc":
                    float(best_finetune["val_auroc"]),

                "val_auprc":
                    float(best_finetune["val_auprc"]),

                "val_accuracy":
                    float(best_finetune["val_accuracy"]),

                "val_loss":
                    float(best_finetune["val_loss"]),

                "finetune_minutes":
                    get_total_minutes(finetune_history)
            })

    validation_metrics = read_evaluation_metrics(
        finetune_dir,
        "validation"
    )

    for key, value in validation_metrics.items():

        row[key.replace("validation_", "val_")] = value

    row.update(
        read_evaluation_metrics(
            finetune_dir,
            "test"
        )
    )

    if (
        "pretrain_minutes" in row
        and "finetune_minutes" in row
    ):

        row["total_minutes"] = (
            row["pretrain_minutes"]
            + row["finetune_minutes"]
        )

    return row, pretrain_history, finetune_history


# ============================================================
# 6. COLLECT ALL RESULTS
# ============================================================

def collect_all_results(args):

    rows = []

    pretrain_histories = {}

    finetune_histories = {}

    supervised_row, supervised_history = (
        collect_supervised_results(args)
    )

    if supervised_row is not None:
        rows.append(supervised_row)

    for tau in sorted(set(args.contexts)):

        row, pretrain_history, finetune_history = (
            collect_ebcl_results(tau, args)
        )

        rows.append(row)

        if pretrain_history is not None:

            pretrain_histories[tau] = (
                pretrain_history
            )

        if finetune_history is not None:

            finetune_histories[tau] = (
                finetune_history
            )

    rows.extend(PAPER_RESULTS)

    results = pd.DataFrame(rows)

    return (
        results,
        supervised_history,
        pretrain_histories,
        finetune_histories
    )


# ============================================================
# 7. VALIDATION PERFORMANCE COMPARISON
# ============================================================

def plot_validation_comparison(results, output_dir):

    if "val_auroc" not in results.columns:
        return

    df = results[
        results["source"] == "Ours"
    ].dropna(subset=["val_auroc", "val_auprc"])

    if df.empty:
        return

    x = np.arange(len(df))

    width = 0.34

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(
        x - width / 2,
        df["val_auroc"],
        width,
        label="AUROC",
        color=COLORS["auroc"]
    )

    bars2 = ax.bar(
        x + width / 2,
        df["val_auprc"],
        width,
        label="AUPRC",
        color=COLORS["auprc"]
    )

    ax.bar_label(
        bars1,
        fmt="%.3f",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.3f",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        df["model"],
        rotation=20,
        ha="right"
    )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Performance")

    ax.set_title(
        "Validation Performance: Three-Day ICU LOS"
    )

    ax.legend()

    save_figure(
        fig,
        output_dir,
        "validation_comparison.png"
    )


# ============================================================
# 8. TEST PERFORMANCE VS ORIGINAL PAPER
# ============================================================

def plot_test_comparison(results, output_dir):

    df = results.dropna(
        subset=["test_auroc", "test_auprc"]
    )

    # Do not produce a comparison plot containing
    # only published results.
    if not (df["source"] == "Ours").any():

        print(
            "Skipping test comparison: "
            "our test results are not available."
        )

        return

    x = np.arange(len(df))

    width = 0.34

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(
        x - width / 2,
        df["test_auroc"],
        width,
        color=COLORS["auroc"],
        label="AUROC"
    )

    bars2 = ax.bar(
        x + width / 2,
        df["test_auprc"],
        width,
        color=COLORS["auprc"],
        label="AUPRC"
    )

    # Hatch the published results.
    for i, source in enumerate(df["source"]):

        if source == "Paper":

            bars1[i].set_hatch("//")
            bars2[i].set_hatch("//")

    ax.bar_label(bars1, fmt="%.3f", padding=3)
    ax.bar_label(bars2, fmt="%.3f", padding=3)

    ax.set_xticks(x)

    ax.set_xticklabels(
        df["model"],
        rotation=25,
        ha="right"
    )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Test performance")

    ax.set_title(
        "Reproduction Results vs Published EBCL Results"
    )

    ax.legend()

    fig.text(
        0.5,
        0.01,
        "Hatched bars: published results. "
        "Cohorts and training budgets differ.",
        ha="center",
        fontsize=9,
        color="#64748B"
    )

    fig.subplots_adjust(bottom=0.22)

    save_figure(
        fig,
        output_dir,
        "test_comparison.png"
    )


# ============================================================
# 9. CONTEXT-LENGTH ABLATION
# ============================================================

def plot_context_ablation(results, output_dir):

    if "val_auroc" not in results.columns:
        return

    df = results[
        (results["source"] == "Ours")
        & results["pretrain_context"].notna()
    ].dropna(subset=["val_auroc", "val_auprc"])

    df = df.sort_values("pretrain_context")

    if df.empty:

        print(
            "Skipping context ablation: "
            "no EBCL fine-tuning results."
        )

        return

    baseline = results[
        (results["source"] == "Ours")
        & results["pretrain_context"].isna()
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        df["pretrain_context"],
        df["val_auroc"],
        marker="o",
        linewidth=2.5,
        color=COLORS["auroc"],
        label="EBCL validation AUROC"
    )

    ax.plot(
        df["pretrain_context"],
        df["val_auprc"],
        marker="s",
        linewidth=2.5,
        color=COLORS["auprc"],
        label="EBCL validation AUPRC"
    )

    if not baseline.empty:

        ax.axhline(
            baseline.iloc[0]["val_auroc"],
            linestyle="--",
            color=COLORS["auroc"],
            alpha=0.7,
            label="Supervised AUROC"
        )

        ax.axhline(
            baseline.iloc[0]["val_auprc"],
            linestyle="--",
            color=COLORS["auprc"],
            alpha=0.7,
            label="Supervised AUPRC"
        )

    ax.set_xscale("log", base=2)

    ax.set_xticks(CONTEXTS)

    ax.set_xticklabels(CONTEXTS)

    ax.set_xlabel(
        "Maximum observations per side during pretraining"
    )

    ax.set_ylabel("Validation performance")

    ax.set_title(
        "Effect of Contrastive Pretraining Context Length"
    )

    ax.legend()

    save_figure(
        fig,
        output_dir,
        "context_ablation.png"
    )


# ============================================================
# 10. COMPUTATIONAL COST
# ============================================================

def plot_computational_cost(results, output_dir):

    required = [
        "pretrain_minutes",
        "finetune_minutes"
    ]

    if not set(required).issubset(results.columns):
        return

    df = results[
        results["source"] == "Ours"
    ].dropna(subset=required)

    if df.empty:
        return

    x = np.arange(len(df))

    pretrain_hours = df["pretrain_minutes"] / 60

    finetune_hours = df["finetune_minutes"] / 60

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x,
        pretrain_hours,
        color=COLORS["pre"],
        label="Contrastive pretraining"
    )

    ax.bar(
        x,
        finetune_hours,
        bottom=pretrain_hours,
        color=COLORS["post"],
        label="Supervised training / fine-tuning"
    )

    totals = pretrain_hours + finetune_hours

    for i, total in enumerate(totals):

        ax.annotate(
            f"{total:.2f} h",
            (i, total),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center"
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        df["model"],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("Training time (hours)")

    ax.set_title(
        "Computational Cost Across Experiments"
    )

    ax.set_ylim(
        0,
        max(totals) * 1.15
    )

    ax.legend()

    save_figure(
        fig,
        output_dir,
        "computational_cost.png"
    )


# ============================================================
# 11. PERFORMANCE VS COMPUTATIONAL COST
# ============================================================

def plot_performance_vs_cost(results, output_dir):

    required = ["total_minutes", "val_auroc"]

    if not set(required).issubset(results.columns):
        return

    df = results[
        results["source"] == "Ours"
    ].dropna(subset=required)

    if len(df) < 2:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for _, row in df.iterrows():

        hours = row["total_minutes"] / 60

        is_baseline = pd.isna(
            row["pretrain_context"]
        )

        color = (
            COLORS["supervised"]
            if is_baseline
            else COLORS["ebcl"]
        )

        ax.scatter(
            hours,
            row["val_auroc"],
            color=color,
            s=100
        )

        ax.annotate(
            row["model"],
            (hours, row["val_auroc"]),
            xytext=(7, 7),
            textcoords="offset points"
        )

    ax.set_xlabel("Total training time (hours)")

    ax.set_ylabel("Validation AUROC")

    ax.set_title(
        "Predictive Performance vs Computational Cost"
    )

    save_figure(
        fig,
        output_dir,
        "performance_vs_cost.png"
    )


# ============================================================
# 12. CONTRASTIVE PRETRAINING CURVES
# ============================================================

def plot_pretraining_curves(histories, output_dir):

    if not histories:
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    for tau, history in sorted(histories.items()):

        color = CONTEXT_COLORS[tau]

        ax.plot(
            history["epoch"],
            history["train_loss"],
            linestyle="--",
            color=color,
            alpha=0.6,
            label=f"Tau {tau}: Train"
        )

        ax.plot(
            history["epoch"],
            history["val_loss"],
            marker="o",
            color=color,
            label=f"Tau {tau}: Validation"
        )

    ax.set_xlabel("Pretraining epoch")

    ax.set_ylabel("Contrastive loss")

    ax.set_title(
        "EBCL Contrastive Pretraining Learning Curves"
    )

    ax.legend(ncol=2)

    save_figure(
        fig,
        output_dir,
        "pretraining_curves.png"
    )

def plot_contrastive_diagnostics(histories, output_dir):

    if not histories:
        return

    metrics = [
        (
            "val_retrieval_accuracy",
            "Retrieval Accuracy",
            "Accuracy",
            "contrastive_retrieval.png"
        ),
        (
            "val_mrr",
            "Mean Reciprocal Rank",
            "MRR",
            "contrastive_mrr.png"
        ),
        (
            "val_similarity_gap",
            "Positive-Negative Similarity Gap",
            "Cosine similarity gap",
            "contrastive_similarity_gap.png"
        ),
        (
            "val_temperature",
            "Learned Contrastive Temperature",
            "Temperature",
            "contrastive_temperature.png"
        )
    ]

    for metric, title, ylabel, filename in metrics:

        fig, ax = plt.subplots(figsize=(10, 6))

        plotted = False

        for tau, history in sorted(histories.items()):

            if metric not in history.columns:
                continue

            ax.plot(
                history["epoch"],
                history[metric],
                marker="o",
                linewidth=2,
                color=CONTEXT_COLORS[tau],
                label=f"EBCL-{tau}"
            )

            plotted = True

        if not plotted:
            plt.close(fig)
            continue

        if metric == "val_retrieval_accuracy":

            ax.axhline(
                1 / 16,
                linestyle="--",
                color=COLORS["supervised"],
                label="Random reference (1/16)"
            )

            ax.set_ylim(0, 1)

            ax.yaxis.set_major_formatter(
                PercentFormatter(xmax=1)
            )

        elif metric == "val_mrr":
            ax.set_ylim(0, 1)

        ax.set_xlabel("Pretraining epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

        save_figure(fig, output_dir, filename)

    # Positive and negative similarities

    fig, ax = plt.subplots(figsize=(11, 6))

    plotted = False

    for tau, history in sorted(histories.items()):

        required = [
            "val_positive_similarity",
            "val_negative_similarity"
        ]

        if not set(required).issubset(history.columns):
            continue

        color = CONTEXT_COLORS[tau]

        ax.plot(
            history["epoch"],
            history["val_positive_similarity"],
            marker="o",
            color=color,
            linewidth=2,
            label=f"EBCL-{tau}: Positive"
        )

        ax.plot(
            history["epoch"],
            history["val_negative_similarity"],
            marker="s",
            linestyle="--",
            color=color,
            linewidth=2,
            label=f"EBCL-{tau}: Negative"
        )

        plotted = True

    if plotted:

        ax.set_xlabel("Pretraining epoch")
        ax.set_ylabel("Mean cosine similarity")
        ax.set_title("Positive vs Negative Pair Similarity")
        ax.legend(ncol=2)

        save_figure(
            fig,
            output_dir,
            "contrastive_pair_similarity.png"
        )

    else:
        plt.close(fig)


# ============================================================
# 13. SUPERVISED FINE-TUNING CURVES
# ============================================================

def plot_finetuning_curves(
    supervised_history,
    finetune_histories,
    output_dir
):

    if (
        supervised_history is None
        and not finetune_histories
    ):
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    if supervised_history is not None:

        ax.plot(
            supervised_history["epoch"],
            supervised_history["val_auroc"],
            marker="o",
            linestyle="--",
            linewidth=2,
            color=COLORS["supervised"],
            label="Supervised Transformer"
        )

    for tau, history in sorted(
        finetune_histories.items()
    ):

        ax.plot(
            history["epoch"],
            history["val_auroc"],
            marker="o",
            linewidth=2,
            color=CONTEXT_COLORS[tau],
            label=f"EBCL-{tau}"
        )

    ax.set_xlabel("Downstream training epoch")

    ax.set_ylabel("Validation AUROC")

    ax.set_title(
        "Downstream Learning Curves"
    )

    ax.legend()

    save_figure(
        fig,
        output_dir,
        "finetuning_curves.png"
    )


# ============================================================
# 14. CONTEXT AVAILABILITY
# ============================================================

def plot_context_availability(output_dir):

    df = CONTEXT_AVAILABILITY

    x = np.arange(len(df))

    width = 0.35

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    # --------------------------------------------------------
    # Mean observations
    # --------------------------------------------------------

    ax = axes[0]

    ax.bar(
        x - width / 2,
        df["mean_pre"],
        width,
        color=COLORS["pre"],
        label="PRE"
    )

    ax.bar(
        x + width / 2,
        df["mean_post"],
        width,
        color=COLORS["post"],
        label="POST"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(df["context"])

    ax.set_xlabel("Maximum context length")

    ax.set_ylabel("Mean retained observations")

    ax.set_title(
        "Observation Availability"
    )

    ax.legend()

    # --------------------------------------------------------
    # Percentage of full contexts
    # --------------------------------------------------------

    ax = axes[1]

    ax.plot(
        x,
        df["full_pre_pct"],
        marker="o",
        color=COLORS["pre"],
        label="Full PRE context"
    )

    ax.plot(
        x,
        df["full_post_pct"],
        marker="s",
        color=COLORS["post"],
        label="Full POST context"
    )

    ax.plot(
        x,
        df["full_both_pct"],
        marker="^",
        color=COLORS["paper"],
        label="Full PRE and POST"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(df["context"])

    ax.set_ylim(0, 105)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_xlabel("Maximum context length")

    ax.set_ylabel("Training events")

    ax.set_title(
        "Percentage With Complete Context"
    )

    ax.legend()

    fig.suptitle(
        "PRE/POST Context Availability in MIMIC-IV",
        fontsize=16,
        fontweight="bold"
    )

    save_figure(
        fig,
        output_dir,
        "context_availability.png"
    )


# ============================================================
# 15. CALCULATE PERFORMANCE IMPROVEMENTS
# ============================================================

def add_improvements(results):

    baseline = results[
        (results["source"] == "Ours")
        & results["pretrain_context"].isna()
    ]

    if baseline.empty:
        return results

    baseline = baseline.iloc[0]

    for metric in [
        "val_auroc",
        "val_auprc",
        "test_auroc",
        "test_auprc"
    ]:

        if metric not in results.columns:
            continue

        baseline_value = baseline.get(
            metric,
            np.nan
        )

        if pd.isna(baseline_value):
            continue

        column = f"{metric}_gain_pp"

        # Percentage-point improvement.
        results[column] = np.where(
            results["source"] == "Ours",
            100 * (
                results[metric] - baseline_value
            ),
            np.nan
        )

    return results


def main():

    args = parse_args()

    configure_plots()

    output_dir = args.output_root / (
        f"comparison"
        f"_prebs{args.pretrain_batch_size}"
        f"_downtau{args.downstream_context}"
        f"_seed{args.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nEBCL EXPERIMENT COMPARISON")
    print("=" * 70)

    (
        results,
        supervised_history,
        pretrain_histories,
        finetune_histories
    ) = collect_all_results(args)

    results = add_improvements(results)

    # --------------------------------------------------------
    # Save consolidated results
    # --------------------------------------------------------

    csv_path = output_dir / "model_comparison.csv"

    results.to_csv(
        csv_path,
        index=False
    )

    CONTEXT_AVAILABILITY.to_csv(
        output_dir / "context_availability.csv",
        index=False
    )

    display_columns = [

        "model",

        "status",

        "val_auroc",

        "val_auprc",

        "test_auroc",

        "test_auprc",

        "total_minutes",

        "val_auroc_gain_pp",

        "test_auroc_gain_pp"
    ]

    display_columns = [
        col for col in display_columns
        if col in results.columns
    ]

    print("\nMODEL COMPARISON")
    print("=" * 70)

    print(
        results[display_columns]
        .round(4)
        .fillna("--")
        .to_string(index=False)
    )

    print("\nResults saved to:", csv_path)

    # --------------------------------------------------------
    # Generate figures
    # --------------------------------------------------------

    plot_validation_comparison(
        results,
        output_dir
    )

    plot_test_comparison(
        results,
        output_dir
    )

    plot_context_ablation(
        results,
        output_dir
    )

    plot_computational_cost(
        results,
        output_dir
    )

    plot_performance_vs_cost(
        results,
        output_dir
    )

    plot_pretraining_curves(
        pretrain_histories,
        output_dir
    )

    plot_contrastive_diagnostics(
        pretrain_histories,
        output_dir
    )

    plot_finetuning_curves(
        supervised_history,
        finetune_histories,
        output_dir
    )

    plot_context_availability(
        output_dir
    )

    print("\nRESULTS COMPARISON COMPLETE")
    print("=" * 70)

    print("Output directory:", output_dir)


if __name__ == "__main__":

    main()