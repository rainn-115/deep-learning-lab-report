#!/usr/bin/env python3
"""
Generate publication-style figures from results/ into assets/ for README.md.
Uses only numpy + matplotlib.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
    })


def plot_perturbation_examples(sample_npz: Path, out_path: Path):
    data = np.load(sample_npz)
    suite_order = ["Clean", "RotShift", "Noise", "Occlusion", "Combined"]
    suite_labels = [
        "Clean\n(Standard)",
        "RotShift\n(±30°, ±15%)",
        "Noise\n(σ=0.35)",
        "Occlusion\n(8×8 Cutout)",
        "Combined\n(All Perturb.)",
    ]
    fig, axes = plt.subplots(5, 10, figsize=(12.5, 6.4))
    for r, (key, label) in enumerate(zip(suite_order, suite_labels)):
        imgs = data[key]
        for c in range(10):
            ax = axes[r, c]
            ax.imshow(imgs[c], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Digit {c}", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold", rotation=0, labelpad=48, va="center")
    fig.suptitle("MNIST Perturbation Stress-Test Suite (Same 10 Digits Across 5 Conditions)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.06, 0.0, 1.0, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history_json: Path, out_path: Path):
    with open(history_json, "r", encoding="utf-8") as f:
        hist = json.load(f)

    models = [
        ("MLP-Sigmoid", "#94a3b8", "--"),
        ("MLP-ReLU", "#f59e0b", "--"),
        ("Base-CNN", "#ef4444", "-"),
        ("Full-CNN", "#2563eb", "-"),
        ("Compact-GAP-CNN", "#10b981", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    epochs = np.arange(1, len(hist["Base-CNN"]["train_loss"]) + 1)

    for name, color, ls in models:
        if name not in hist:
            continue
        ax1.plot(epochs, hist[name]["val_loss"], label=name, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)
        ax2.plot(epochs, hist[name]["val_acc"], label=name, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)

    ax1.set_title("Validation Loss vs. Epoch (Clean Val Set)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()

    ax2.set_title("Validation Accuracy vs. Epoch (Clean Val Set)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(88, 100)
    ax2.legend(loc="lower right")

    fig.suptitle("Training Dynamics: Activation, Architecture & Regularization Comparison", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(summary_json: Path, out_path: Path):
    with open(summary_json, "r", encoding="utf-8") as f:
        rows = json.load(f)["summary"]

    names = [r["id"] for r in rows]
    metrics = [
        ("Clean", "#3b82f6"),
        ("RotShift", "#f59e0b"),
        ("Noise", "#8b5cf6"),
        ("Occlusion", "#14b8a6"),
        ("Combined", "#ef4444"),
    ]

    x = np.arange(len(names))
    width = 0.16

    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    for i, (m, color) in enumerate(metrics):
        vals = [r[m] for r in rows]
        offset = (i - 2) * width
        bars = ax.bar(x + offset, vals, width, label=m, color=color, alpha=0.9)
        if m == "Combined":
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.8,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#b91c1c",
                )

    ax.axvline(2.5, color="#64748b", linestyle=":", linewidth=1.2)
    ax.text(1.0, 102.5, "Stage 1: Baselines", ha="center", fontsize=9.5, fontweight="bold", color="#334155")
    ax.text(6.0, 102.5, "Stage 2: Controlled Ablations on Base-CNN (+ Compact GAP)", ha="center", fontsize=9.5, fontweight="bold", color="#334155")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 109)
    ax.set_title("Controlled Comparison & Ablation Results Across All 5 Evaluation Suites (Red labels = Combined Stress Acc)", pad=32)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_severity_curves(summary_json: Path, out_path: Path):
    with open(summary_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    rot_sweep = data["rot_sweep"]
    noise_sweep = data["noise_sweep"]

    models = [
        ("MLP-ReLU", "#f59e0b", "--", "s"),
        ("Base-CNN", "#ef4444", "-", "^"),
        ("Full-CNN", "#2563eb", "-", "o"),
        ("Compact-GAP-CNN", "#10b981", "-", "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    for name, color, ls, mk in models:
        degs = sorted([int(k) for k in rot_sweep[name].keys()])
        accs = [rot_sweep[name][str(d)] for d in degs]
        ax1.plot(degs, accs, label=name, color=color, linestyle=ls, marker=mk, linewidth=2.2, markersize=5.5)

        sigmas = sorted([float(k) for k in noise_sweep[name].keys()])
        n_accs = [noise_sweep[name][str(s)] for s in sigmas]
        ax2.plot(sigmas, n_accs, label=name, color=color, linestyle=ls, marker=mk, linewidth=2.2, markersize=5.5)

    ax1.set_title("Robustness vs. Rotation Severity (±Angle)")
    ax1.set_xlabel("Rotation Angle (degrees)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(20, 102)
    ax1.legend()

    ax2.set_title("Robustness vs. Gaussian Noise Severity (σ)")
    ax2.set_xlabel("Gaussian Noise Std (σ)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(20, 102)
    ax2.legend()

    fig.suptitle("Stage 3: Graceful Degradation Under Increasing Real-World Perturbation Severity", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_errors(cm_npz: Path, mis_npz: Path, out_path: Path):
    cms = np.load(cm_npz)
    mis = np.load(mis_npz)

    fig = plt.figure(figsize=(13.5, 9.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.9], hspace=0.44, wspace=0.22)

    for idx, (model_key, title) in enumerate([
        ("Base-CNN", "Base-CNN Confusion Matrix (Combined Stress Test)"),
        ("Full-CNN", "Full-CNN Confusion Matrix (Combined Stress Test)"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        cm = cms[model_key]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        thresh = cm.max() * 0.55
        for i in range(10):
            for j in range(10):
                val = cm[i, j]
                if val > 0:
                    ax.text(
                        j, i, str(val),
                        ha="center", va="center",
                        fontsize=7.5,
                        color="white" if val > thresh else "#0f172a",
                        fontweight="bold" if i == j else "normal",
                    )
        ax.grid(False)

    # Bottom row: 12 highest-confidence failure cases of Full-CNN on Combined test
    sub_gs = gs[1, :].subgridspec(2, 6, wspace=0.25, hspace=0.45)
    imgs = mis["images"]
    trues = mis["true"]
    preds = mis["pred"]
    confs = mis["conf"]

    for i in range(min(12, len(imgs))):
        r, c = divmod(i, 6)
        ax = fig.add_subplot(sub_gs[r, c])
        ax.imshow(imgs[i], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"T:{trues[i]} → P:{preds[i]} ({confs[i]*100:.0f}%)", fontsize=8.5, color="#b91c1c")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    fig.text(0.5, 0.44, "Top-12 High-Confidence Failure Cases of Full-CNN on Combined Stress Test (T: True, P: Predicted)", ha="center", fontsize=11, fontweight="bold")
    fig.suptitle("Stage 4: Error Analysis — Confusion Matrices & Hard Failure Cases", fontsize=13, fontweight="bold", y=0.98)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    setup_style()
    plot_perturbation_examples(res_dir / "sample_images.npz", assets_dir / "fig1_perturbation_examples.png")
    plot_training_curves(res_dir / "history.json", assets_dir / "fig2_training_curves.png")
    plot_ablation_bars(res_dir / "summary.json", assets_dir / "fig3_ablation_bar.png")
    plot_severity_curves(res_dir / "summary.json", assets_dir / "fig4_severity_curves.png")
    plot_confusion_and_errors(res_dir / "confusion_matrices.npz", res_dir / "misclassified.npz", assets_dir / "fig5_confusion_and_errors.png")
    print("Generated all 5 figures in:", assets_dir)


if __name__ == "__main__":
    main()
