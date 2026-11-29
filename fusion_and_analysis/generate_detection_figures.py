import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = r"d:\RGBtoHSI\thesis_overleaf2\figures"

# =========================================================================
# FIGURE A: Clean regeneration of detection_comparison_16runs_v4.png
# Fixes legend overlap and label typo ("Class-Weighted Sampling")
# =========================================================================
def plot_ablation_16runs():
    labels = [
        "RGB Baseline\n(3-ch, 512px)",
        "Native HSI\n(31-ch, 512px)",
        "COCO→VOC\n(31-ch HSI)",
        "Conv Adapter\n(31 → 3)",
        "PCA2\nReduction",
        "Spectral-Spatial\nDual Branch",
        "Class-Weighted\nSampling",
        "Native31\nFine-Tuning",
        "WBF Fusion\n(IoU 0.55)",
        "NMS Fusion\n(IoU 0.80)",
        "E1 Ensemble\n(IoU 0.70)",
        "NMS Fusion\n(IoU 0.60)",
    ]
    map50 = [
        0.77740, 0.77498, 0.77592,
        0.76610, 0.75953, 0.75147,
        0.76827, 0.76810,
        0.76441, 0.78589, 0.79584, 0.80013
    ]
    map95 = [
        0.61199, 0.60596, 0.60442,
        0.60260, 0.59128, 0.58214,
        0.59924, 0.60040,
        0.56605, 0.62395, 0.62500, 0.62186
    ]

    # Colors matched by group
    c50 = [
        "#24578a", "#2b6e4e", "#2b6e4e",
        "#6e737b", "#6e737b", "#6e737b",
        "#7d4a44", "#7d4a44",
        "#d05aa5", "#d95f02", "#c82829", "#e09f00"
    ]
    c95 = [
        "#6cb0dc", "#6ec284", "#6ec284",
        "#b5b5d8", "#b5b5d8", "#b5b5d8",
        "#b89490", "#b89490",
        "#ef9bd0", "#fcae6b", "#ef8a8b", "#f8d06b"
    ]

    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=220)
    x = np.arange(len(labels))
    w = 0.38

    bars50 = ax.bar(x - w/2, map50, width=w, color=c50, edgecolor="black", linewidth=0.6, zorder=3)
    bars95 = ax.bar(x + w/2, map95, width=w, color=c95, edgecolor="black", linewidth=0.6, zorder=3)

    # Reference baselines (Seed 42 RGB)
    ax.axhline(0.77740, color="#24578a", linestyle="--", linewidth=1.3, zorder=2, label="RGB Baseline mAP$_{50}$ (0.7774)")
    ax.axhline(0.61199, color="#6cb0dc", linestyle=":", linewidth=1.5, zorder=2, label="RGB Baseline mAP$_{50:95}$ (0.6120)")

    # Value annotations
    for b, val in zip(bars50, map50):
        ax.text(b.get_x() + b.get_width()/2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    for b, val in zip(bars95, map95):
        ax.text(b.get_x() + b.get_width()/2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    # Group dividers and non-overlapping headers
    for div in [2.5, 5.5, 7.5]:
        ax.axvline(div, color="#d0d0d0", linewidth=1.0, zorder=1)

    ax.text(1.0, 0.865, "Single-Modality & Transfer", ha="center", va="center", fontsize=10, fontweight="bold", color="#222222")
    ax.text(4.0, 0.865, "Stem Adaptations", ha="center", va="center", fontsize=10, fontweight="bold", color="#444444")
    ax.text(6.5, 0.865, "Optimization", ha="center", va="center", fontsize=10, fontweight="bold", color="#5c3530")
    ax.text(9.5, 0.865, "Spatial-Spectral Decision Fusion", ha="center", va="center", fontsize=10, fontweight="bold", color="#b82424")

    ax.set_ylim(0.50, 0.895)
    ax.set_xlim(-0.65, len(labels) - 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Detection Accuracy (mAP)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    # Clean legend placed above the plot area
    p50 = mpatches.Patch(facecolor="#24578a", edgecolor="black", label="mAP$_{50}$")
    p95 = mpatches.Patch(facecolor="#6cb0dc", edgecolor="black", label="mAP$_{50:95}$")
    h_lines, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=[p50, p95] + h_lines,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9
    )

    fig.suptitle(
        "PASCAL VOC 2012 — Downstream Detection Across Modalities, Adaptations, and Decision Fusion (RT-DETR-l, Seed 42)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(OUT_DIR, "detection_comparison_16runs_v4.png")
    plt.savefig(out_path, dpi=220)
    plt.close()
    print("Saved:", out_path)


# =========================================================================
# FIGURE B: Complete PASCAL VOC 2012 Multi-Seed Comparison (V4 Main Figure)
# =========================================================================
def plot_voc_multiseed_v4():
    # Data verified from Drive V4 outputs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)

    # Panel (a): Three Detector Families (5 Seeds RGB vs HSI)
    detectors = ["YOLO11s\n(Best Epoch, n=5)", "Faster R-CNN\n(Best Epoch, n=5)", "RT-DETR-l\n(Epoch 30, n=5)"]
    rgb_means = [0.7148, 0.6683, 0.7812]
    rgb_sds   = [0.0024, 0.0021, 0.0044]
    hsi_means = [0.6918, 0.6470, 0.7454]
    hsi_sds   = [0.0033, 0.0026, 0.0137]
    deltas    = [-0.0231, -0.0213, -0.0358]

    x = np.arange(len(detectors))
    w = 0.34
    b1 = ax1.bar(x - w/2, rgb_means, yerr=rgb_sds, capsize=4, width=w, color="#24578a", edgecolor="black", linewidth=0.7, label="3-ch RGB Baseline", zorder=3)
    b2 = ax1.bar(x + w/2, hsi_means, yerr=hsi_sds, capsize=4, width=w, color="#2b6e4e", edgecolor="black", linewidth=0.7, label="31-ch Restormer-HSI", zorder=3)

    for b, m, s in zip(b1, rgb_means, rgb_sds):
        ax1.text(b.get_x() + b.get_width()/2, m + s + 0.006, f"{m:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1a3f66")
    for b, m, s, d in zip(b2, hsi_means, hsi_sds, deltas):
        ax1.text(b.get_x() + b.get_width()/2, m + s + 0.006, f"{m:.4f}\n({d*100:+.2f} pp)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e4f38")

    ax1.set_ylim(0.58, 0.84)
    ax1.set_xticks(x)
    ax1.set_xticklabels(detectors, fontsize=9, fontweight="bold")
    ax1.set_ylabel("Validation mAP$_{50}$", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Multi-Seed Single-Model Comparison (5 Seeds)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel (b): RT-DETR-l Modality & Control Disentanglement + E1 Fusion
    # Compare 3-seed matched Epoch 30 (42,123,456) + Seed 42 Decision Fusion E1
    cond_labels = [
        "3-ch RGB\n(Ep. 30, n=3)",
        "Repeated-RGB\n(Ep. 30, n=3)",
        "Restormer-HSI\n(Ep. 30, n=3)",
        "E1 NMS Fusion\n(S42, IoU 0.70)",
        "F3 NMS Fusion\n(S42, IoU 0.60)"
    ]
    c_means = [0.7807, 0.7675, 0.7501, 0.7958, 0.8001]
    c_sds   = [0.0054, 0.0052, 0.0170, 0.0,    0.0]
    c_cols  = ["#24578a", "#7f8c8d", "#2b6e4e", "#c82829", "#e09f00"]

    x2 = np.arange(len(cond_labels))
    bars2 = ax2.bar(x2, c_means, yerr=c_sds, capsize=4, width=0.50, color=c_cols, edgecolor="black", linewidth=0.7, zorder=3)
    ax2.axhline(0.7807, color="#24578a", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    for b, m, s in zip(bars2, c_means, c_sds):
        offset = s + 0.004 if s > 0 else 0.004
        ax2.text(
            b.get_x() + b.get_width()/2, m + offset, f"{m:.4f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6), zorder=4
        )

    ax2.set_ylim(0.70, 0.83)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cond_labels, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Validation mAP$_{50}$", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Repeated-RGB Control & Decision Fusion (RT-DETR-l)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    fig.suptitle("PASCAL VOC 2012 — Multi-Seed Single-Detector Parity Gap vs. Decision Fusion Breakthrough", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(OUT_DIR, "voc_multiseed_comparison_v4.png")
    plt.savefig(out_path, dpi=220)
    plt.close()
    print("Saved:", out_path)

if __name__ == "__main__":
    plot_ablation_16runs()
    plot_voc_multiseed_v4()
