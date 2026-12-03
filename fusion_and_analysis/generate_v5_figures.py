import argparse
import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_RGB = "#0F3D6E"
C_HSI = "#9A3412"
C_REP = "#4B5563"
C_ENS = "#14532D"
C_GRID = "#D1D5DB"

REPO_ROOT = Path(__file__).resolve().parent.parent


# fig 2: multi-seed voc 2012 mAP50
def make_fig2(out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.70), gridspec_kw={"width_ratios": [1.05, 1.30]})

    families = ["YOLO11s\n(best, n=5)", "Faster R-CNN\n(best, n=5)", "RT-DETR-l\n(ep.30, n=5)"]
    rgb_m = np.array([0.7148, 0.6683, 0.7812])
    rgb_sd = np.array([0.0024, 0.0021, 0.0046])
    hsi_m = np.array([0.6918, 0.6470, 0.7452])
    hsi_sd = np.array([0.0033, 0.0026, 0.0136])
    deltas = ["-2.31 pp", "-2.13 pp", "-3.60 pp"]

    x = np.arange(len(families))
    off = 0.15
    for i in range(len(families)):
        ax1.plot([x[i] - off, x[i] + off], [rgb_m[i], hsi_m[i]], color="#9CA3AF", lw=1.0, ls=":", zorder=1)

    ax1.errorbar(x - off, rgb_m, yerr=rgb_sd, fmt="o", color=C_RGB, markersize=6.2, capsize=3.5, elinewidth=1.2, capthick=1.0, label="RGB (3-ch)", zorder=3)
    ax1.errorbar(x + off, hsi_m, yerr=hsi_sd, fmt="s", color=C_HSI, markersize=6.0, capsize=3.5, elinewidth=1.2, capthick=1.0, label="Restormer-HSI", zorder=3)

    for i in range(len(families)):
        ax1.text(x[i] - off, rgb_m[i] + rgb_sd[i] + 0.0055, f"{rgb_m[i]:.4f}", ha="center", va="bottom", fontsize=8.0, color=C_RGB, fontweight="bold")
        ax1.text(x[i] + off, hsi_m[i] - hsi_sd[i] - 0.0065, f"{hsi_m[i]:.4f}", ha="center", va="top", fontsize=8.0, color=C_HSI, fontweight="bold")
        dx = 0.30 if i < 2 else -0.32
        ax1.text(x[i] + dx, 0.5 * (rgb_m[i] + hsi_m[i]), deltas[i], ha="center", va="center", fontsize=7.8, color="#111827",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#9CA3AF", lw=0.6))

    ax1.set_xticks(x)
    ax1.set_xticklabels(families, fontsize=8.0)
    ax1.set_xlim(-0.52, 2.58)
    ax1.set_ylim(0.610, 0.822)
    ax1.set_ylabel(r"PASCAL VOC 2012 $\mathrm{mAP}_{50}$")
    ax1.grid(axis="y", color=C_GRID, ls="--", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D1D5DB", borderpad=0.35, fontsize=8.0)
    ax1.text(-0.15, 1.03, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", color="#111827")

    labels_b = ["RGB\n(n=3)", "Rep.-RGB\n(n=3)", "HSI\n(n=3)", "B1 RGB\n(n=1)", "E1 NMS\n(0.70)", "F3 NMS\n(0.60)"]
    xb = np.array([0.0, 1.0, 2.0, 3.25, 4.25, 5.25])
    m3, sd3, cols3, mk3 = [0.7805, 0.7675, 0.7498], [0.0055, 0.0052, 0.0170], [C_RGB, C_REP, C_HSI], ["o", "^", "s"]
    for idx in range(3):
        ax2.errorbar(xb[idx], m3[idx], yerr=sd3[idx], fmt=mk3[idx], color=cols3[idx], markersize=6.2, capsize=3.5, elinewidth=1.2, capthick=1.0, zorder=3)
        y_t = m3[idx] + sd3[idx] + 0.0038 if idx == 0 else m3[idx] - sd3[idx] - 0.0042
        va_t = "bottom" if idx == 0 else "top"
        ax2.text(xb[idx], y_t, f"{m3[idx]:.4f}", ha="center", va=va_t, fontsize=8.0, color=cols3[idx], fontweight="bold")

    m1, cols1, mk1 = [0.7774, 0.7958, 0.8001], [C_RGB, C_ENS, C_ENS], ["o", "D", "D"]
    for j, idx in enumerate([3, 4, 5]):
        ax2.plot(xb[idx], m1[j], marker=mk1[j], color=cols1[j], markersize=6.4,
                 markerfacecolor=("white" if j == 0 else C_ENS), markeredgewidth=1.4, linestyle="None", zorder=3)
        y_t = m1[j] - 0.0052 if j == 0 else m1[j] + 0.0042
        va_t = "top" if j == 0 else "bottom"
        ax2.text(xb[idx], y_t, f"{m1[j]:.4f}", ha="center", va=va_t, fontsize=8.0, color=cols1[j], fontweight="bold")

    ax2.axvline(2.62, color="#6B7280", ls="--", lw=0.9)
    ax2.text(1.00, 0.825, "Matched 3-seed\n(epoch 30)", ha="center", va="top", fontsize=7.9, color="#374151", fontweight="bold")
    ax2.text(4.25, 0.825, "Seed 42\n(best / val-tuned)", ha="center", va="top", fontsize=7.9, color=C_ENS, fontweight="bold")

    ax2.hlines(0.7805, -0.35, 2.55, colors=C_RGB, linestyles=":", lw=0.95)
    ax2.hlines(0.7774, 2.70, 5.65, colors=C_RGB, linestyles="-.", lw=0.95)
    ax2.text(2.50, 0.7828, "3-seed RGB", ha="right", fontsize=7.8, color=C_RGB)
    ax2.text(5.60, 0.7720, "B1 RGB", ha="right", fontsize=7.8, color=C_RGB)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.9)
    ax2.set_xlim(-0.48, 5.75)
    ax2.set_ylim(0.712, 0.831)
    ax2.grid(axis="y", color=C_GRID, ls="--", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(-0.11, 1.03, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", color="#111827")

    fig.tight_layout(pad=0.55, w_pad=0.95)
    fig.savefig(os.path.join(out_dir, "fig2_voc_multiseed_v5.pdf"))
    fig.savefig(os.path.join(out_dir, "fig2_voc_multiseed_v5.png"), dpi=300)
    plt.close(fig)


# fig s1: seed-42 training curves (online resource 1)
def make_fig3(out_dir):
    epochs = np.arange(1, 31)
    rgb_m50 = np.array([
        0.00425, 0.02523, 0.65282, 0.70327, 0.73345, 0.74391, 0.75086, 0.75317, 0.76070, 0.76418,
        0.76154, 0.77107, 0.77872, 0.78003, 0.77627, 0.77606, 0.77429, 0.77523, 0.77665, 0.77789,
        0.77709, 0.77743, 0.77734, 0.77632, 0.77684, 0.77594, 0.77547, 0.77584, 0.77532, 0.77464,
    ])
    hsi_m50 = np.array([
        0.00000, 0.12801, 0.62333, 0.67671, 0.70999, 0.73017, 0.73378, 0.75473, 0.75513, 0.75601,
        0.75769, 0.75856, 0.76329, 0.76862, 0.77598, 0.77054, 0.77156, 0.77513, 0.77409, 0.77320,
        0.77364, 0.77286, 0.77281, 0.77244, 0.77143, 0.77155, 0.77122, 0.77048, 0.77043, 0.76964,
    ])
    rgb_m95 = np.array([
        0.00205, 0.01430, 0.48465, 0.52858, 0.55569, 0.56834, 0.58049, 0.58003, 0.58421, 0.59195,
        0.59307, 0.60210, 0.60930, 0.61102, 0.60916, 0.61042, 0.60952, 0.60826, 0.61067, 0.61222,
        0.61130, 0.61151, 0.61188, 0.61166, 0.61184, 0.61119, 0.61054, 0.61054, 0.60973, 0.60898,
    ])
    hsi_m95 = np.array([
        0.00000, 0.06838, 0.46131, 0.50565, 0.53647, 0.56000, 0.55611, 0.57941, 0.58015, 0.58484,
        0.58977, 0.58871, 0.59471, 0.59988, 0.60485, 0.60169, 0.60152, 0.60608, 0.60602, 0.60516,
        0.60542, 0.60456, 0.60488, 0.60492, 0.60463, 0.60426, 0.60363, 0.60300, 0.60254, 0.60193,
    ])

    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.20), gridspec_kw={"height_ratios": [1.0, 1.05]})
    for ax, r_a, h_a, ylab, tag in [
        (axes[0, 0], rgb_m50, hsi_m50, r"$\mathrm{mAP}_{50}$ (all epochs)", "(a)"),
        (axes[0, 1], rgb_m95, hsi_m95, r"$\mathrm{mAP}_{50:95}$ (all epochs)", "(b)"),
    ]:
        ax.plot(epochs, r_a, "-o", color=C_RGB, lw=1.25, ms=3.0, label="RGB (3-ch)")
        ax.plot(epochs, h_a, "--s", color=C_HSI, lw=1.25, ms=2.9, label="Restormer-HSI (31-ch)")
        ax.set_xlim(0.5, 30.5)
        ax.set_ylabel(ylab)
        ax.grid(color=C_GRID, ls="--", lw=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.14, 1.04, tag, transform=ax.transAxes, fontsize=9.2, fontweight="bold")
        if tag == "(a)":
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    ep_z = epochs[11:]
    ax = axes[1, 0]
    ax.plot(ep_z, rgb_m50[11:], "-o", color=C_RGB, lw=1.35, ms=3.5)
    ax.plot(ep_z, hsi_m50[11:], "--s", color=C_HSI, lw=1.35, ms=3.4)
    ax.scatter([14], [rgb_m50[13]], s=46, facecolors="none", edgecolors=C_RGB, lw=1.5, zorder=5)
    ax.scatter([15], [hsi_m50[14]], s=46, facecolors="none", edgecolors=C_HSI, lw=1.5, zorder=5)
    ax.annotate("RGB peak ep.14\n(0.7800)", xy=(14, rgb_m50[13]), xytext=(16.5, 0.7815),
                fontsize=7.9, color=C_RGB, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RGB, lw=0.85))
    ax.annotate("HSI peak ep.15\n(0.7760)", xy=(15, hsi_m50[14] - 0.0010), xytext=(14.6, 0.7575),
                ha="left", fontsize=7.9, color=C_HSI, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_HSI, lw=0.85))
    ax.set_xlim(11.5, 30.5)
    ax.set_xticks([12, 15, 18, 21, 24, 27, 30])
    ax.set_ylim(0.755, 0.787)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel(r"$\mathrm{mAP}_{50}$ (epochs 12–30)")
    ax.grid(color=C_GRID, ls="--", lw=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.14, 1.04, "(c)", transform=ax.transAxes, fontsize=9.2, fontweight="bold")

    ax = axes[1, 1]
    ax.plot(ep_z, rgb_m95[11:], "-o", color=C_RGB, lw=1.35, ms=3.5)
    ax.plot(ep_z, hsi_m95[11:], "--s", color=C_HSI, lw=1.35, ms=3.4)
    ax.scatter([20], [rgb_m95[19]], s=46, facecolors="none", edgecolors=C_RGB, lw=1.5, zorder=5)
    ax.scatter([18], [hsi_m95[17]], s=46, facecolors="none", edgecolors=C_HSI, lw=1.5, zorder=5)
    ax.annotate("RGB peak ep.20\n(0.6122)", xy=(20, rgb_m95[19]), xytext=(21.4, 0.6140),
                fontsize=7.9, color=C_RGB, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RGB, lw=0.85))
    ax.annotate("HSI peak ep.18\n(0.6061)", xy=(18, hsi_m95[17]), xytext=(19.8, 0.5905),
                fontsize=7.9, color=C_HSI, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_HSI, lw=0.85))
    ax.set_xlim(11.5, 30.5)
    ax.set_xticks([12, 15, 18, 21, 24, 27, 30])
    ax.set_ylim(0.585, 0.619)
    ax.set_xlabel("Training epoch")
    ax.set_ylabel(r"$\mathrm{mAP}_{50:95}$ (epochs 12–30)")
    ax.grid(color=C_GRID, ls="--", lw=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.14, 1.04, "(d)", transform=ax.transAxes, fontsize=9.2, fontweight="bold")

    fig.tight_layout(pad=0.65, h_pad=0.9, w_pad=1.0)
    fig.savefig(os.path.join(out_dir, "fig3_training_curves_v5.pdf"))
    fig.savefig(os.path.join(out_dir, "fig3_training_curves_v5.png"), dpi=300)
    plt.close(fig)


# fig 3 (main text ablation delta plot, saved as fig4_ablations_v5): reads results/stage2_seed42_ablations.csv
def make_fig4(out_dir):
    csv_path = REPO_ROOT / "results" / "stage2_seed42_ablations.csv"
    with csv_path.open(encoding="utf-8") as f:
        by_id = {r["id"]: (float(r["map50"]), float(r["map50_95"])) for r in csv.DictReader(f)}

    order = [
        ("F3", "F3: NMS (IoU 0.60)"),
        ("E1", "E1: NMS (IoU 0.70)"),
        ("F2", "F2: NMS (IoU 0.80)"),
        ("F1", "F1: WBF (IoU 0.55)"),
        ("C1", "C1: COCO\u2192VOC HSI"),
        ("B2", "B2: Native31 HSI"),
        ("Res2", "Res2: HSI 640 px"),
        ("A4", "A4: Class-Weighted"),
        ("A5", "A5: 10-Ep. Fine-Tune"),
        ("A1", "A1: 31\u21923 Adapter"),
        ("A3", "A3: PCA (2 comp.)"),
        ("A6", "A6: 40-Ep. Schedule"),
        ("A2", "A2: Dual-Branch Stem"),
    ]
    b1_50, b1_95 = by_id["B1"]

    labels = [lbl for _, lbl in order][::-1]
    d50 = np.array([(by_id[k][0] - b1_50) * 100.0 for k, _ in order][::-1])
    d95 = np.array([(by_id[k][1] - b1_95) * 100.0 for k, _ in order][::-1])
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6.85, 2.95))
    ax.axvline(0.0, color="#111827", lw=1.0, ls="--", zorder=1)
    ax.axhspan(len(labels) - 3.5, len(labels) - 0.5, color="#EBF7EE", alpha=0.72, zorder=0)
    ax.axhline(len(labels) - 3.5, color=C_ENS, lw=0.80, ls=":", zorder=1)

    for i in range(len(labels)):
        ax.plot([d50[i], d95[i]], [y[i], y[i]], color="#9CA3AF", lw=1.15, zorder=2)

    ax.scatter(d50, y, marker="o", s=36, color=C_RGB, label=r"$\Delta \mathrm{mAP}_{50}$ vs. B1 RGB", zorder=4)
    ax.scatter(d95, y, marker="s", s=34, color=C_HSI, label=r"$\Delta \mathrm{mAP}_{50:95}$ vs. B1 RGB", zorder=4)

    for i in [len(labels) - 1, len(labels) - 2, len(labels) - 3]:
        ax.text(max(d50[i], d95[i]) + 0.16, y[i], f"{d50[i]:+.2f} / {d95[i]:+.2f} pp",
                va="center", ha="left", fontsize=8.0, color=C_ENS, fontweight="bold")
    f1_idx = len(labels) - 4
    ax.text(d95[f1_idx] + 0.05, y[f1_idx] - 0.48, f"{d50[f1_idx]:+.2f} / {d95[f1_idx]:+.2f} pp",
            va="top", ha="left", fontsize=7.8, color=C_HSI, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.1)
    ax.set_xlim(-5.25, 4.85)
    ax.set_xlabel(r"Difference vs. Seed-42 single-model RGB B1 ($\Delta\mathrm{mAP}_{50}$ / $\Delta\mathrm{mAP}_{50:95}$, pp)")
    ax.grid(axis="x", color=C_GRID, ls="--", lw=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.14, 4.0, f"B1 RGB = 0.00 pp\n({b1_50:.4f} / {b1_95:.4f})", fontsize=8.0, color="#111827")
    ax.text(-5.05, len(labels) - 0.78, "Val-tuned class-wise NMS\n(B2 + C1; labels: mAP50 / mAP50:95)",
            fontsize=7.9, color=C_ENS, fontweight="bold", va="top")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=8.0)

    fig.tight_layout(pad=0.55)
    fig.savefig(os.path.join(out_dir, "fig4_ablations_v5.pdf"))
    fig.savefig(os.path.join(out_dir, "fig4_ablations_v5.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="figures_v5")
    out = p.parse_args().out_dir
    os.makedirs(out, exist_ok=True)
    make_fig2(out)
    make_fig3(out)
    make_fig4(out)
    print(f"saved fig2, fig3, fig4 -> {out}")
