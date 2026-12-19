import argparse
import csv
import json
import os
import matplotlib.pyplot as plt
import numpy as np

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

CATEGORIES = {
    "Noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}

CATEGORY_COLORS = {
    "Clean": "#2b6cb0",
    "Noise": "#c53030",
    "Blur": "#d69e2e",
    "Weather": "#2f855a",
    "Digital": "#6b46c1",
}

MODEL_PALETTE = [
    "#2b6cb0",
    "#c53030",
    "#2f855a",
    "#805ad5",
    "#dd6b20",
    "#319795",
]


def load_history_csv(csv_path: str) -> dict[str, list[float]]:
    data: dict[str, list[float]] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, val in row.items():
                data.setdefault(key, []).append(float(val))
    return data


def plot_training_curves(
    csv_map: dict[str, str],
    title: str = "Training Progress (Loss & Accuracy per Epoch)",
    out_path: str | None = None,
    show_val_ema: bool = True,
):
    """Plots training loss and training accuracy (plus optional EMA val accuracy) against epoch."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    for idx, (label, path) in enumerate(csv_map.items()):
        hist = load_history_csv(path)
        epochs = hist["epoch"]
        color = MODEL_PALETTE[idx % len(MODEL_PALETTE)]

        ax_loss.plot(epochs, hist["train_loss"], label=f"{label} (total)", color=color, linewidth=1.8)
        if len(csv_map) == 1 and "ce_loss" in hist:
            ax_loss.plot(epochs, hist["ce_loss"], label="CE loss", color="#718096", linestyle="--", linewidth=1.3)

        ax_acc.plot(epochs, hist["train_acc"], label=f"{label} train", color=color, linewidth=1.8)
        if show_val_ema and "ema_val_acc" in hist:
            ax_acc.plot(
                epochs,
                hist["ema_val_acc"],
                label=f"{label} val (EMA)",
                color=color,
                linestyle="--",
                alpha=0.8,
                linewidth=1.4,
            )

    ax_loss.set_title("Training Loss vs. Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle=":", alpha=0.5)
    ax_loss.legend(frameon=False, fontsize=8.5)

    ax_acc.set_title("Training & Validation Accuracy vs. Epoch")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.grid(True, linestyle=":", alpha=0.5)
    ax_acc.legend(frameon=False, fontsize=8.5)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved training curve to {out_path}")
    return fig


def plot_overall_evaluation(
    eval_json: str,
    title: str = "Overall Evaluation Error (CIFAR-10 & CIFAR-10-C Severity 5)",
    out_path: str | None = None,
):
    """Plots the 17-bar rubric evaluation chart (train, original, 15 corruptions) + avg-error line."""
    with open(eval_json) as f:
        res = json.load(f)

    labels = ["train", "original"] + CORRUPTIONS
    errors = [res["errors"][k] for k in labels]
    avg_err = res["avg_cifar10c_error"]

    corr_to_cat = {c: cat for cat, names in CATEGORIES.items() for c in names}
    bar_colors = [CATEGORY_COLORS["Clean"], CATEGORY_COLORS["Clean"]] + [
        CATEGORY_COLORS[corr_to_cat[c]] for c in CORRUPTIONS
    ]

    fig, ax = plt.subplots(figsize=(15, 5.6), dpi=150)
    x = np.arange(len(labels))
    bars = ax.bar(x, errors, color=bar_colors, width=0.72, edgecolor="#1a202c", linewidth=0.5)

    ax.axhline(avg_err, color="#1a202c", linestyle="--", linewidth=1.6, label=f"CIFAR-10-C Avg Error = {avg_err:.4f}")
    ax.axhline(0.20, color="#e53e3e", linestyle=":", linewidth=1.2, alpha=0.8, label="Bonus Target (< 0.20)")

    for bar, val in zip(bars, errors):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.008,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=45,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_ylabel("Error Rate (1 - Accuracy)")
    ax.set_ylim(0.0, min(1.0, max(errors + [0.25]) + 0.09))
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Category legend patches + reference lines
    handles, legend_labels = ax.get_legend_handles_labels()
    for cat, color in CATEGORY_COLORS.items():
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="#1a202c", linewidth=0.5))
        legend_labels.append(cat)
    ax.legend(handles, legend_labels, ncol=4, loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved evaluation chart to {out_path}")
    return fig


def plot_architecture_comparison(
    eval_map: dict[str, str],
    title: str = "Architecture Comparison Across CIFAR-10-C Categories (Severity 5)",
    out_path: str | None = None,
):
    """Plots grouped category + avg-error comparison across models (CNN, ViT, CNN+Transformer, Ensemble)."""
    groups = ["original", "Noise", "Blur", "Weather", "Digital", "Avg C-10-C"]
    model_names = list(eval_map.keys())

    values = {}
    for name, path in eval_map.items():
        with open(path) as f:
            res = json.load(f)
        values[name] = [
            res["errors"]["original"],
            res["category_errors"]["Noise"],
            res["category_errors"]["Blur"],
            res["category_errors"]["Weather"],
            res["category_errors"]["Digital"],
            res["avg_cifar10c_error"],
        ]

    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
    x = np.arange(len(groups))
    n_models = len(model_names)
    width = 0.78 / max(n_models, 1)

    for i, name in enumerate(model_names):
        offset = (i - (n_models - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            values[name],
            width=width * 0.94,
            label=name,
            color=MODEL_PALETTE[i % len(MODEL_PALETTE)],
            edgecolor="#1a202c",
            linewidth=0.4,
        )
        for bar, val in zip(bars, values[name]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.006,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=45 if n_models > 3 else 0,
            )

    ax.axhline(0.20, color="#e53e3e", linestyle=":", linewidth=1.2, alpha=0.8, label="Target (< 0.20)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylabel("Error Rate (1 - Accuracy)")
    max_v = max(max(v) for v in values.values())
    ax.set_ylim(0.0, min(1.0, max_v + 0.08))
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved comparison chart to {out_path}")
    return fig


def _parse_label_path_pairs(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        label, path = item.split("=", 1)
        out[label] = path
    return out


def main():
    parser = argparse.ArgumentParser(description="Generate rubric training & CIFAR-10-C evaluation charts.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Plot training loss & accuracy curves")
    p_tr.add_argument("--inputs", nargs="+", required=True, help="Pairs of Label=path/to/history.csv")
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--title", default="Training Progress (Loss & Accuracy per Epoch)")
    p_tr.add_argument("--no-val", action="store_true")

    p_ev = sub.add_parser("eval", help="Plot 17-bar overall evaluation chart")
    p_ev.add_argument("--input", required=True, help="Path to eval JSON")
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--title", default="Overall Evaluation Error (CIFAR-10 & CIFAR-10-C Severity 5)")

    p_cmp = sub.add_parser("compare", help="Plot multi-architecture category comparison chart")
    p_cmp.add_argument("--inputs", nargs="+", required=True, help="Pairs of Label=path/to/eval.json")
    p_cmp.add_argument("--out", required=True)
    p_cmp.add_argument("--title", default="Architecture Comparison Across CIFAR-10-C Categories (Severity 5)")

    args = parser.parse_args()
    if args.cmd == "train":
        plot_training_curves(_parse_label_path_pairs(args.inputs), title=args.title, out_path=args.out, show_val_ema=not args.no_val)
    elif args.cmd == "eval":
        plot_overall_evaluation(args.input, title=args.title, out_path=args.out)
    elif args.cmd == "compare":
        plot_architecture_comparison(_parse_label_path_pairs(args.inputs), title=args.title, out_path=args.out)


if __name__ == "__main__":
    main()
