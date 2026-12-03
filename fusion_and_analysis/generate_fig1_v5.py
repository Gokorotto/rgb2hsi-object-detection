import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C_NAVY = "#0F2A4A"
C_TEAL = "#0F4C5C"
C_GREEN = "#14532D"
C_AMBER = "#9A3412"
C_SLATE = "#111827"

BG_BLUE = "#EAF2FA"
BG_TEAL = "#E6F4F1"
BG_GREEN = "#EBF7EE"
BG_AMBER = "#FEF3E7"
BG_GRAY = "#F3F4F6"


def draw_box(ax, x, y, w, h, title, lines, ec, fc, title_fs=8.5, body_fs=8.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.05, edgecolor=ec, facecolor=fc, zorder=3,
    )
    ax.add_patch(box)
    n = 1 + len(lines)
    ys = [y + h * (1.0 - (i + 0.62) / (n + 0.24)) for i in range(n)]
    ax.text(x + w / 2, ys[0], title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=ec, zorder=4)
    for idx, line in enumerate(lines, start=1):
        ax.text(x + w / 2, ys[idx], line, ha="center", va="center",
                fontsize=body_fs, color=C_SLATE, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=C_SLATE, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        linewidth=1.05, linestyle=ls, color=color, zorder=5,
    ))


# fig 1: two-stage workflow at 174mm (6.85 in) width
def make_fig1(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.85, 3.15))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 7.65)
    ax.axis("off")

    # stage containers
    ax.add_patch(FancyBboxPatch((0.12, 4.78), 14.56, 2.74, boxstyle="round,pad=0.04,rounding_size=0.14",
                                lw=0.95, ls="--", ec=C_NAVY, fc="#F8FAFC", zorder=1))
    ax.add_patch(FancyBboxPatch((0.12, 0.12), 14.56, 3.74, boxstyle="round,pad=0.04,rounding_size=0.14",
                                lw=0.95, ls="--", ec=C_GREEN, fc="#F7FCF9", zorder=1))
    ax.text(0.32, 7.30, "Stage I: Spectral Reconstruction (NTIRE 2020 Clean; 17 Models Benchmarked)",
            fontsize=8.3, fontweight="bold", color=C_NAVY, va="center", zorder=4)
    ax.text(0.32, 0.34, "Stage II: Object Detection & Exploratory Fusion (PASCAL VOC 2012: 5,717 train / 5,823 val)",
            fontsize=8.2, fontweight="bold", color=C_GREEN, va="center", zorder=4)

    # stage 1 boxes
    draw_box(ax, 0.34, 5.06, 3.05, 1.88,
             "Input RGB Image",
             [r"$I_{\mathrm{RGB}} \in \mathbb{R}^{3\times H\times W}$", "NTIRE / VOC / COCO"],
             C_NAVY, BG_GRAY, title_fs=8.5, body_fs=8.0)

    draw_box(ax, 4.42, 5.06, 5.55, 1.88,
             "Restormer-Large (Selected)",
             [r"6-Block Single-Res. Stack ($C\!=\!96$, 8 heads)",
              r"$\ell_2$-Norm. MDTA + GDFN (MRAE 0.0497)"],
             C_NAVY, BG_BLUE, title_fs=8.5, body_fs=8.0)

    draw_box(ax, 11.00, 5.06, 3.44, 1.88,
             "Reconstructed HSI",
             [r"$\hat{I}_{\mathrm{HSI}} \in \mathbb{R}^{31\times H\times W}$", "400–700 nm (10 nm)"],
             C_TEAL, BG_TEAL, title_fs=8.5, body_fs=8.0)

    draw_arrow(ax, 3.43, 6.00, 4.38, 6.00, C_NAVY)
    ax.text(3.90, 6.18, "3-ch", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)
    draw_arrow(ax, 10.01, 6.00, 10.96, 6.00, C_TEAL)
    ax.text(10.48, 6.18, "31-ch", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)

    # stage 2 boxes
    draw_box(ax, 0.34, 0.78, 2.80, 2.74,
             "Rep.-RGB Control",
             [r"$I_{\mathrm{rep}}[c]\!=\!I_{\mathrm{RGB}}[c\ \mathrm{mod}\ 3]$",
              "31-ch tiled RGB",
              "RT-DETR-l (3 seeds)"],
             C_AMBER, BG_AMBER, title_fs=8.2, body_fs=7.9)

    draw_box(ax, 4.18, 0.78, 3.85, 2.74,
             "Steps 1–2: Single Detectors",
             ["3/31 cyclic stem (31-ch)",
              "YOLO11s, Faster R-CNN,",
              "RT-DETR-l (5 paired seeds)",
              "+ AWAN/HSCNN (2 seeds)"],
             C_TEAL, BG_TEAL, title_fs=8.2, body_fs=7.9)

    draw_box(ax, 8.66, 2.26, 2.50, 1.26,
             "Native31 (B2)",
             ["RT-DETR-l (s42)"],
             C_GREEN, BG_GREEN, title_fs=8.1, body_fs=7.9)

    draw_box(ax, 8.66, 0.78, 2.50, 1.26,
             "COCO\u2192VOC (C1)",
             ["RT-DETR-l (s42)"],
             C_GREEN, BG_GREEN, title_fs=8.1, body_fs=7.9)

    draw_box(ax, 11.88, 0.78, 2.58, 2.74,
             "Step 3: Class NMS",
             [r"$\bigcup_{m=1}^{20}\mathrm{NMS}_\theta$",
              r"$(\mathcal{B}_{\mathrm{B2}}^{(m)}\cup\mathcal{B}_{\mathrm{C1}}^{(m)})$",
              r"F2/E1/F3 (.8/.7/.6)"],
             C_GREEN, BG_GREEN, title_fs=8.1, body_fs=7.9)

    # cross-stage arrows
    draw_arrow(ax, 1.74, 5.02, 1.74, 3.56, C_AMBER, ls="--")
    ax.text(1.74, 4.32, "Cyclic tiling", ha="center", va="center", fontsize=8.0, fontweight="bold",
            color=C_AMBER, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"), zorder=6)

    draw_arrow(ax, 3.18, 2.15, 4.14, 2.15, C_AMBER, ls="--")
    ax.text(3.66, 2.34, "Ctrl.", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color=C_AMBER, bbox=dict(boxstyle="round,pad=0.06", fc="#F7FCF9", ec="none"), zorder=6)

    ax.plot([12.72, 12.72], [5.02, 4.32], color=C_TEAL, lw=1.1, zorder=4)
    ax.plot([6.10, 12.72], [4.32, 4.32], color=C_TEAL, lw=1.1, zorder=4)
    draw_arrow(ax, 6.10, 4.32, 6.10, 3.56, C_TEAL)
    draw_arrow(ax, 9.91, 4.32, 9.91, 3.56, C_TEAL)
    ax.text(9.35, 4.32, "31-ch reconstructed HSI cubes", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none"), zorder=6)

    ax.plot([8.07, 8.34], [2.15, 2.15], color="#4B5563", lw=0.95, ls=":", zorder=4)
    ax.plot([8.34, 8.34], [1.41, 2.89], color="#4B5563", lw=0.95, ls=":", zorder=4)
    draw_arrow(ax, 8.34, 2.89, 8.62, 2.89, "#4B5563", ls=":")
    draw_arrow(ax, 8.34, 1.41, 8.62, 1.41, "#4B5563", ls=":")

    ax.plot([11.20, 11.52], [2.89, 2.89], color=C_GREEN, lw=1.05, zorder=4)
    ax.plot([11.52, 11.52], [2.89, 2.55], color=C_GREEN, lw=1.05, zorder=4)
    draw_arrow(ax, 11.52, 2.55, 11.84, 2.55, C_GREEN)
    ax.text(11.52, 3.00, r"$\mathcal{B}_{\mathrm{B2}}$", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GREEN)

    ax.plot([11.20, 11.52], [1.41, 1.41], color=C_GREEN, lw=1.05, zorder=4)
    ax.plot([11.52, 11.52], [1.41, 1.75], color=C_GREEN, lw=1.05, zorder=4)
    draw_arrow(ax, 11.52, 1.75, 11.84, 1.75, C_GREEN)
    ax.text(11.52, 1.30, r"$\mathcal{B}_{\mathrm{C1}}$", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_GREEN)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(os.path.join(out_dir, "fig1_pipeline_v5.pdf"))
    fig.savefig(os.path.join(out_dir, "fig1_pipeline_v5.png"), dpi=300)
    plt.close(fig)
    print(f"saved fig1 -> {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="figures_v5")
    make_fig1(p.parse_args().out_dir)
