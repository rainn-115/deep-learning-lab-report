#!/usr/bin/env python3
"""
Generate Stage 5 figures (KD Ablation + Quantization/Latency Pareto Frontier)
into assets/ using only numpy + matplotlib.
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
        "legend.framealpha": 0.92,
    })


def plot_kd_ablation(data: dict, out_path: Path):
    teacher = data["teacher"]
    kd_rows = data["kd_ablation"]
    micro = data["micro_comparison"]

    # Extract T-sweep (alpha=0.5) and alpha-sweep (T=4)
    t_points = sorted([r for r in kd_rows if r["alpha"] == 0.5], key=lambda r: r["temperature"])
    a_points = sorted([r for r in kd_rows if r["temperature"] == 4.0], key=lambda r: r["alpha"])

    fig = plt.figure(figsize=(14.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.28)

    # Panel A: Temperature Sweep
    ax1 = fig.add_subplot(gs[0, 0])
    ts = [r["temperature"] for r in t_points]
    ax1.plot(ts, [r["Combined"] for r in t_points], marker="o", linewidth=2.2, color="#2563eb", label="Combined Stress")
    ax1.plot(ts, [r["Perturbed_Avg"] for r in t_points], marker="s", linewidth=2.0, linestyle="--", color="#10b981", label="Perturbed Avg")
    ax1.axhline(teacher["Combined"], color="#ef4444", linestyle=":", linewidth=1.6, label=f"Teacher Combined ({teacher['Combined']:.1f}%)")
    nokd = next(r for r in kd_rows if r["alpha"] == 0.0)
    ax1.axhline(nokd["Combined"], color="#64748b", linestyle="-.", linewidth=1.4, label=f"No-KD Combined ({nokd['Combined']:.1f}%)")
    ax1.set_xticks(ts)
    ax1.set_title("KD Temperature Sweep (α=0.5)")
    ax1.set_xlabel("Temperature (T)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(86, 98.5)
    ax1.legend(fontsize=8.2, loc="lower right")

    # Panel B: Alpha Sweep
    ax2 = fig.add_subplot(gs[0, 1])
    alphas = [r["alpha"] for r in a_points]
    ax2.plot(alphas, [r["Combined"] for r in a_points], marker="o", linewidth=2.2, color="#2563eb", label="Combined Stress")
    ax2.plot(alphas, [r["Perturbed_Avg"] for r in a_points], marker="s", linewidth=2.0, linestyle="--", color="#10b981", label="Perturbed Avg")
    ax2.axhline(teacher["Combined"], color="#ef4444", linestyle=":", linewidth=1.6, label=f"Teacher ({teacher['Combined']:.1f}%)")
    ax2.set_xticks(alphas)
    ax2.set_title("KD Soft-Loss Weight Sweep (T=4)")
    ax2.set_xlabel("Distillation Weight (α)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(86, 98.5)
    ax2.legend(fontsize=8.2, loc="lower right")

    # Panel C: Student Recovery Comparison (Compact-GAP 5.6x & Micro-DSConv ~38x)
    ax3 = fig.add_subplot(gs[0, 2])
    best_id = data["meta"]["best_compact_kd"]["id"]
    best_compact = next(r for r in kd_rows if r["id"] == best_id)
    groups = [
        ("Teacher\n(422K)", teacher),
        ("Compact\nNo-KD (75K)", nokd),
        ("Compact\n+KD (75K)", best_compact),
        ("Micro\nNo-KD (11K)", micro[0]),
        ("Micro\n+KD (11K)", micro[1]),
    ]
    x = np.arange(len(groups))
    w = 0.26
    m_keys = [("Clean", "#3b82f6"), ("Perturbed_Avg", "#10b981"), ("Combined", "#ef4444")]
    for i, (k, color) in enumerate(m_keys):
        vals = [g[1][k] for g in groups]
        bars = ax3.bar(x + (i - 1) * w, vals, w, label=k, color=color, alpha=0.9)
        if k == "Combined":
            for b, v in zip(bars, vals):
                ax3.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#b91c1c",
                )
    ax3.set_xticks(x)
    ax3.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax3.set_ylim(72, 104)
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.set_title("Knowledge Distillation Recovery Across Students")
    ax3.legend(ncol=3, fontsize=8.3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax3.set_title("Knowledge Distillation Recovery Across Students", pad=26)

    fig.suptitle("Stage 5A: Knowledge Distillation Ablations & Robustness Recovery", fontsize=13, fontweight="bold", y=1.03)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_quant_pareto(data: dict, out_path: Path):
    dep = data["deployment"]
    model_names = ["Teacher-FullAug", "Compact-GAP-NoKD", "Compact-GAP-KD", "Micro-DSConv-NoKD", "Micro-DSConv-KD"]
    colors = {
        "Teacher-FullAug": "#ef4444",
        "Compact-GAP-NoKD": "#64748b",
        "Compact-GAP-KD": "#2563eb",
        "Micro-DSConv-NoKD": "#f59e0b",
        "Micro-DSConv-KD": "#10b981",
    }
    # Careful custom label offsets (dx, dy) to guarantee zero overlap
    label_offsets = {
        "Teacher-FullAug": (0.012, -0.35),
        "Compact-GAP-NoKD": (0.015, 0.30),
        "Compact-GAP-KD": (0.014, -0.36),
        "Micro-DSConv-NoKD": (0.012, 0.30),
        "Micro-DSConv-KD": (0.012, -0.42),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))

    # Left: Pareto Bubble Chart (1-Thread CPU Latency vs Combined Accuracy; bubble size ~ disk KB)
    for m in model_names:
        fp32 = next(r for r in dep if r["model"] == m and r["precision"] == "FP32")
        int8 = next(r for r in dep if r["model"] == m and r["precision"] == "INT8")
        c = colors[m]

        s_fp = max(55, np.sqrt(fp32["size_kb"]) * 14)
        s_in = max(55, np.sqrt(int8["size_kb"]) * 14)

        ax1.scatter(fp32["cpu_1t_ms"], fp32["Combined"], s=s_fp, color=c, alpha=0.30, edgecolors=c, linewidths=1.8)
        ax1.scatter(int8["cpu_1t_ms"], int8["Combined"], s=s_in, color=c, alpha=0.92, edgecolors="#0f172a", linewidths=1.2, label=m)

        ax1.annotate(
            "",
            xy=(int8["cpu_1t_ms"], int8["Combined"]),
            xytext=(fp32["cpu_1t_ms"], fp32["Combined"]),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.6, alpha=0.8),
        )
        dx, dy = label_offsets[m]
        ax1.text(
            int8["cpu_1t_ms"] + dx,
            int8["Combined"] + dy,
            f"INT8 ({int8['size_kb']:.0f}KB)",
            fontsize=7.6,
            ha="left" if dx >= 0 else "right",
            va="center",
            color="#0f172a",
            fontweight="bold",
        )

    ax1.set_xlim(0.145, 0.39)
    ax1.set_ylim(88.2, 95.6)
    ax1.set_title("Edge Pareto Frontier: Latency vs. Combined Acc\n(Hollow=FP32 → Solid=INT8; Bubble Size ∝ Model KB)", pad=10)
    ax1.set_xlabel("Single-Frame CPU Latency (ms, 1 Thread — Lower is Better)")
    ax1.set_ylabel("Combined Stress Test Accuracy (%, Higher is Better)")
    ax1.legend(fontsize=8.0, loc="upper right", markerscale=0.7)

    # Right: Model Size (KB) & Single-Frame CPU FPS Comparison (FP32 vs INT8)
    focus = ["Teacher-FullAug", "Compact-GAP-NoKD", "Micro-DSConv-NoKD"]
    short_labels = ["Teacher\n(422K)", "Compact-GAP\n(75K)", "Micro-DSConv\n(11K)"]
    x = np.arange(len(focus))
    w = 0.34

    fp32_kb = [next(r for r in dep if r["model"] == m and r["precision"] == "FP32")["size_kb"] for m in focus]
    int8_kb = [next(r for r in dep if r["model"] == m and r["precision"] == "INT8")["size_kb"] for m in focus]
    fp32_fps = [next(r for r in dep if r["model"] == m and r["precision"] == "FP32")["cpu_1t_fps"] for m in focus]
    int8_fps = [next(r for r in dep if r["model"] == m and r["precision"] == "INT8")["cpu_1t_fps"] for m in focus]

    b1 = ax2.bar(x - w / 2, fp32_kb, w, color="#94a3b8", label="FP32 Size (KB)")
    b2 = ax2.bar(x + w / 2, int8_kb, w, color="#2563eb", label="INT8 Size (KB)")
    for b, v in zip(b1, fp32_kb):
        ax2.text(b.get_x() + b.get_width() / 2, v + 30, f"{v:.0f}KB", ha="center", va="bottom", fontsize=8.2)
    for b, v in zip(b2, int8_kb):
        ax2.text(b.get_x() + b.get_width() / 2, v + 30, f"{v:.0f}KB", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1d4ed8")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels)
    ax2.set_ylabel("Model Disk Footprint (KB)")
    ax2.set_ylim(0, max(fp32_kb) * 1.25)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x - w / 2, fp32_fps, marker="s", color="#f59e0b", linewidth=2.0, linestyle="--", label="FP32 1T CPU FPS")
    ax2_r.plot(x + w / 2, int8_fps, marker="o", color="#10b981", linewidth=2.4, label="INT8 1T CPU FPS")
    for xi, fps in zip(x + w / 2, int8_fps):
        ax2_r.text(xi, fps + 220, f"{fps:.0f} FPS", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#047857")
    ax2_r.set_ylabel("Single-Frame CPU Throughput (FPS)")
    ax2_r.set_ylim(0, max(max(fp32_fps), max(int8_fps)) * 1.32)
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, ncol=2, fontsize=8.0, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax2.set_title("Model Footprint Reduction (KB) & Single-Frame Speedup (FPS)", pad=36)

    fig.suptitle("Stage 5B: Static INT8 Quantization & Robotic Edge Inference Benchmarks", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_kd_diagnosis(diag: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left: Patient 25-epoch Cosine LR (Full 54k)
    p_rows = diag["patient_25ep"]
    archs = ["Compact-GAP\n(75K)", "Micro-DSConv\n(11K)"]
    x = np.arange(len(archs))
    w = 0.30

    nokd_p = [next(r for r in p_rows if r["arch"] == a and "No-KD" in r["method"])["Combined"] for a in ["Compact-GAP", "Micro-DSConv"]]
    kd_p = [next(r for r in p_rows if r["arch"] == a and "+KD" in r["method"])["Combined"] for a in ["Compact-GAP", "Micro-DSConv"]]

    b1 = ax1.bar(x - w / 2, nokd_p, w, color="#94a3b8", label="No-KD (25ep Cosine)")
    b2 = ax1.bar(x + w / 2, kd_p, w, color="#2563eb", label="+KD (25ep Cosine, T=4, α=0.5)")
    ax1.axhline(diag["patient_teacher"]["Combined"], color="#ef4444", linestyle=":", linewidth=1.6, label=f"Patient Teacher ({diag['patient_teacher']['Combined']:.1f}%)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(archs)
    ax1.set_ylim(85, 99)
    ax1.set_ylabel("Combined Stress Test Accuracy (%)")
    ax1.set_title("Hypothesis A: Patient 25-Epoch Cosine KD (Full 54k Data)")
    ax1.legend(fontsize=8.2, loc="lower right")

    # Right: Low-Data 5% (2,700 samples)
    l_rows = diag["lowdata_5pct"]
    nokd_l = [next(r for r in l_rows if r["arch"] == a and "No-KD" in r["method"])["Combined"] for a in ["Compact-GAP", "Micro-DSConv"]]
    kd_l = [next(r for r in l_rows if r["arch"] == a and "+KD" in r["method"])["Combined"] for a in ["Compact-GAP", "Micro-DSConv"]]

    b3 = ax2.bar(x - w / 2, nokd_l, w, color="#f59e0b", label="No-KD (5% Data = 2,700 imgs)")
    b4 = ax2.bar(x + w / 2, kd_l, w, color="#10b981", label="+KD (5% Data, T=4, α=0.7)")
    ax2.axhline(diag["patient_teacher"]["Combined"], color="#ef4444", linestyle=":", linewidth=1.6, label=f"Patient Teacher ({diag['patient_teacher']['Combined']:.1f}%)")
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(archs)
    ax2.set_ylim(60, 99)
    ax2.set_ylabel("Combined Stress Test Accuracy (%)")
    ax2.set_title("Hypothesis B: Low-Data Robotic Regime (Only 5% Labeled Data)")
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("Stage 5C: Diagnosing When Knowledge Distillation Succeeds (Patient Schedule & Low-Data Regime)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    with open(root / "results" / "stage5_summary.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_kd_ablation(data, assets / "fig6_kd_ablation.png")
    plot_quant_pareto(data, assets / "fig7_quant_pareto.png")
    diag_path = root / "results" / "stage5_kd_diag.json"
    if diag_path.exists():
        with open(diag_path, "r", encoding="utf-8") as f:
            diag = json.load(f)
        plot_kd_diagnosis(diag, assets / "fig8_kd_diagnosis.png")
    print("Generated Stage 5 figures in:", assets)


if __name__ == "__main__":
    main()
