import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

OUTPUT_ROOT = Path(r"C:\Projects\healthcare-data\experiments")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_CONTEXTS = [32, 64, 128, 256, 512]


def parse_args():

    parser = argparse.ArgumentParser(
        description="Manage EBCL context-length experiments"
    )

    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        choices=VALID_CONTEXTS,
        default=[512, 32, 128]
    )

    parser.add_argument(
        "--pretrain-batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--downstream-batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--pretrain-patience",
        type=int,
        default=3
    )

    parser.add_argument(
        "--finetune-patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--pretrain-lr",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=3e-4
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

    parser.add_argument(
        "--threads",
        type=int,
        default=2
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT
    )

    parser.add_argument(
        "--stage",
        choices=[
            "pretrain",
            "finetune",
            "both",
            "summary"
        ],
        default="both"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    return parser.parse_args()


# EXPERIMENT PATHS
def get_pretrain_dir(tau, args):

    name = (
        f"ebcl_pretrain"
        f"_tau{tau}"
        f"_bs{args.pretrain_batch_size}"
        f"_seed{args.seed}"
    )

    return args.output_root / name


def get_finetune_dir(tau, args):

    name = (
        f"ebcl_finetune"
        f"_pretau{tau}"
        f"_prebs{args.pretrain_batch_size}"
        f"_preseed{args.seed}"
        f"_downtau{args.downstream_context}"
        f"_seed{args.seed}"
    )

    return args.output_root / name


def get_run_status(
    run_dir,
    requested_epochs,
    patience,
    expected_config
):

    latest_path = run_dir / "latest_model.pt"
    best_path = run_dir / "best_model.pt"
    history_path = run_dir / "training_history.csv"

    if not latest_path.exists():

        if best_path.exists() or history_path.exists():

            raise RuntimeError(
                f"Incomplete checkpoint state: {run_dir}"
            )

        return "not_started", 0

    checkpoint = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True
    )


    saved_config = checkpoint["config"]

    for key, expected_value in expected_config.items():

        actual_value = saved_config.get(key)

        if actual_value != expected_value:

            raise ValueError(
                f"Configuration mismatch in {run_dir}: "
                f"{key}={actual_value}, "
                f"expected {expected_value}"
            )

    completed_epochs = checkpoint["epoch"]

    no_improvement = checkpoint.get(
        "epochs_without_improvement",
        0
    )

    completed = (
        completed_epochs >= requested_epochs
        or no_improvement >= patience
    )

    if completed:

        if not best_path.exists():

            raise FileNotFoundError(
                f"Best checkpoint missing: {run_dir}"
            )

        return "complete", completed_epochs

    return "resume", completed_epochs


def execute_command(command, dry_run=False):

    print("\nCOMMAND:")

    print(
        subprocess.list2cmdline(command),
        flush=True
    )

    if dry_run:

        print("Dry run: command not executed.")
        return

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True
    )


# CONTRASTIVE PRETRAINING

def run_pretraining(tau, args):

    run_dir = get_pretrain_dir(tau, args)

    expected_config = {
        "context_length": tau,
        "batch_size": args.pretrain_batch_size,
        "lr": args.pretrain_lr,
        "seed": args.seed
    }

    status, completed_epochs = get_run_status(
        run_dir,
        args.pretrain_epochs,
        args.pretrain_patience,
        expected_config
    )

    print("\n" + "=" * 70)
    print(f"PRETRAINING: TAU = {tau}")
    print("=" * 70)

    print("Status:", status)
    print("Completed epochs:", completed_epochs)

    if status == "complete":

        print("Pretraining already complete.")
        return

    command = [

        sys.executable,
        "-m",
        "training.train_ebcl",

        "--context-length",
        str(tau),

        "--batch-size",
        str(args.pretrain_batch_size),

        "--epochs",
        str(args.pretrain_epochs),

        "--patience",
        str(args.pretrain_patience),

        "--lr",
        str(args.pretrain_lr),

        "--seed",
        str(args.seed),

        "--threads",
        str(args.threads),

        "--output-root",
        str(args.output_root)
    ]

    if status == "resume":

        command.append("--resume")

    execute_command(
        command,
        dry_run=args.dry_run
    )


# SUPERVISED FINE-TUNING

def run_finetuning(tau, args):

    pretrain_dir = get_pretrain_dir(tau, args)

    checkpoint_path = pretrain_dir / "best_model.pt"

    run_dir = get_finetune_dir(tau, args)

    print("\n" + "=" * 70)
    print(f"FINE-TUNING: PRETRAINING TAU = {tau}")
    print("=" * 70)

    if not checkpoint_path.exists():

        if not args.dry_run:

            raise FileNotFoundError(
                f"Pretrained checkpoint not found: "
                f"{checkpoint_path}"
            )

        print(
            "Dry run: pretrained checkpoint "
            "does not exist yet."
        )

    expected_config = {
        "context_length": args.downstream_context,
        "batch_size": args.downstream_batch_size,
        "lr": args.finetune_lr,
        "seed": args.seed,
        "freeze_encoder": False,
        "checkpoint": str(checkpoint_path)
    }

    status, completed_epochs = get_run_status(
        run_dir,
        args.finetune_epochs,
        args.finetune_patience,
        expected_config
    )

    print("Status:", status)
    print("Completed epochs:", completed_epochs)

    if status == "complete":

        print("Fine-tuning already complete.")
        return

    command = [

        sys.executable,
        "-m",
        "training.finetune_ebcl",

        "--checkpoint",
        str(checkpoint_path),

        "--context-length",
        str(args.downstream_context),

        "--batch-size",
        str(args.downstream_batch_size),

        "--epochs",
        str(args.finetune_epochs),

        "--patience",
        str(args.finetune_patience),

        "--lr",
        str(args.finetune_lr),

        "--seed",
        str(args.seed),

        "--threads",
        str(args.threads),

        "--output-root",
        str(args.output_root)
    ]

    if status == "resume":

        command.append("--resume")

    execute_command(
        command,
        dry_run=args.dry_run
    )



def summarize_results(args):

    results = []

    for tau in sorted(set(args.contexts)):

        pretrain_dir = get_pretrain_dir(tau, args)

        finetune_dir = get_finetune_dir(tau, args)

        pretrain_history = (
            pretrain_dir / "training_history.csv"
        )

        finetune_history = (
            finetune_dir / "training_history.csv"
        )

        row = {
            "model": f"EBCL-{tau}",
            "pretrain_context": tau,
            "downstream_context":
                args.downstream_context,
            "pretrain_batch_size":
                args.pretrain_batch_size,
            "downstream_batch_size":
                args.downstream_batch_size,
            "seed": args.seed,
            "status": "not_started"
        }

        # ----------------------------------------------------
        # Pretraining results
        # ----------------------------------------------------

        if pretrain_history.exists():

            df = pd.read_csv(pretrain_history)

            if not df.empty:

                best_idx = df["val_loss"].idxmin()

                best = df.loc[best_idx]

                row.update({

                    "status": "pretraining_results_available",

                    "pretrain_epochs":
                        int(df["epoch"].max()),

                    "best_pretrain_epoch":
                        int(best["epoch"]),

                    "best_pretrain_val_loss":
                        float(best["val_loss"]),

                    "pretrain_minutes":
                        float(df["epoch_minutes"].sum())
                })

        # ----------------------------------------------------
        # Fine-tuning results
        # ----------------------------------------------------

        if finetune_history.exists():

            df = pd.read_csv(finetune_history)

            if not df.empty:

                best_idx = df["val_auroc"].idxmax()

                best = df.loc[best_idx]

                row.update({

                    "status": "finetuning_results_available",

                    "finetune_epochs":
                        int(df["epoch"].max()),

                    "best_finetune_epoch":
                        int(best["epoch"]),

                    "val_auroc":
                        float(best["val_auroc"]),

                    "val_auprc":
                        float(best["val_auprc"]),

                    "val_accuracy":
                        float(best["val_accuracy"]),

                    "val_loss":
                        float(best["val_loss"]),

                    "finetune_minutes":
                        float(df["epoch_minutes"].sum())
                })

        results.append(row)

    summary = pd.DataFrame(results)

    if {
        "pretrain_minutes",
        "finetune_minutes"
    }.issubset(summary.columns):

        summary["total_minutes"] = (
            summary["pretrain_minutes"]
            + summary["finetune_minutes"]
        )

    print("\nEXPERIMENT SUMMARY")
    print("=" * 70)

    print(
        summary.to_string(index=False)
    )

    if not args.dry_run:

        args.output_root.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            args.output_root
            / (
                f"context_ablation"
                f"_prebs{args.pretrain_batch_size}"
                f"_downbs{args.downstream_batch_size}"
                f"_downtau{args.downstream_context}"
                f"_seed{args.seed}.csv"
            )
        )

        summary.to_csv(
            output_path,
            index=False
        )

        print("\nSummary saved to:", output_path)

    return summary



def main():

    args = parse_args()

    args.output_root = args.output_root.resolve()

    if args.pretrain_batch_size < 2:
        raise ValueError("Invalid pretraining batch size.")

    if args.downstream_batch_size < 1:
        raise ValueError("Invalid downstream batch size.")

    if min(
        args.pretrain_epochs,
        args.finetune_epochs,
        args.pretrain_patience,
        args.finetune_patience,
        args.threads
    ) < 1:
        raise ValueError("Training settings must be positive.")

    if min(args.pretrain_lr, args.finetune_lr) <= 0:
        raise ValueError("Learning rates must be positive.")

    # Remove duplicate context lengths while preserving order.
    args.contexts = list(dict.fromkeys(args.contexts))

    print("\nEBCL CONTEXT-LENGTH ABLATION")
    print("=" * 70)

    print("Contexts:", args.contexts)
    print("Stage:", args.stage)
    print("Pretraining epochs:", args.pretrain_epochs)
    print("Fine-tuning epochs:", args.finetune_epochs)
    print("Pretraining batch size:", args.pretrain_batch_size)
    print("Downstream batch size:", args.downstream_batch_size)
    print("Downstream context:", args.downstream_context)
    print("Seed:", args.seed)
    print("Dry run:", args.dry_run)

    if args.stage == "summary":

        summarize_results(args)
        return

    for tau in args.contexts:

        if args.stage in ["pretrain", "both"]:

            run_pretraining(tau, args)

        if args.stage in ["finetune", "both"]:

            run_finetuning(tau, args)

        if not args.dry_run:

            summarize_results(args)

    summarize_results(args)


if __name__ == "__main__":

    main()