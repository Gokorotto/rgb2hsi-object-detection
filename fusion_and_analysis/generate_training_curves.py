import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

epochs = np.arange(1, 31)

rgb_m50 = np.array([
    0.00425, 0.02523, 0.65282, 0.70327, 0.73345, 0.74391, 0.75086, 0.75317,
    0.76070, 0.76418, 0.76154, 0.77107, 0.77872, 0.78003, 0.77627, 0.77606,
    0.77429, 0.77523, 0.77665, 0.77789, 0.77709, 0.77743, 0.77734, 0.77632,
    0.77684, 0.77594, 0.77547, 0.77584, 0.77532, 0.77464
])
hsi_m50 = np.array([
    0.00000, 0.12801, 0.62333, 0.67671, 0.70999, 0.73017, 0.73378, 0.75473,
    0.75513, 0.75601, 0.75769, 0.75856, 0.76329, 0.76862, 0.77598, 0.77054,
    0.77156, 0.77513, 0.77409, 0.77320, 0.77364, 0.77286, 0.77281, 0.77244,
    0.77143, 0.77155, 0.77122, 0.77048, 0.77043, 0.76964
])

rgb_m95 = np.array([
    0.00205, 0.01430, 0.48465, 0.52858, 0.55569, 0.56834, 0.58049, 0.58003,
    0.58421, 0.59195, 0.59307, 0.60210, 0.60930, 0.61102, 0.60916, 0.61042,
    0.60952, 0.60826, 0.61067, 0.61222, 0.61130, 0.61151, 0.61188, 0.61166,
    0.61184, 0.61119, 0.61054, 0.61054, 0.60973, 0.60898
])
hsi_m95 = np.array([
    0.00000, 0.06838, 0.46131, 0.50565, 0.53647, 0.56000, 0.55611, 0.57941,
    0.58015, 0.58484, 0.58977, 0.58871, 0.59471, 0.59988, 0.60485, 0.60169,
    0.60152, 0.60608, 0.60602, 0.60516, 0.60542, 0.60456, 0.60488, 0.60492,
    0.60463, 0.60426, 0.60363, 0.60300, 0.60254, 0.60193
])

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

c_rgb = "#1d4ed8"
c_hsi = "#d97706"

panels = [
    (axes[0], rgb_m50, hsi_m50, r"(a) Validation $\mathrm{mAP}_{50}$ (Seed 42)", r"Validation $\mathrm{mAP}_{50}$", (-0.02, 0.84), (0.755, 0.7865)),
    (axes[1], rgb_m95, hsi_m95, r"(b) Validation $\mathrm{mAP}_{50:95}$ (Seed 42)", r"Validation $\mathrm{mAP}_{50:95}$", (-0.02, 0.66), (0.585, 0.6190)),
]

for ax, y_rgb, y_hsi, title, ylabel, ylim, inset_ylim in panels:
    ax.plot(epochs, y_rgb, "-o", color=c_rgb, lw=1.9, ms=3.4, label="RGB Baseline (3-ch, Seed 42)")
    ax.plot(epochs, y_hsi, "-s", color=c_hsi, lw=1.9, ms=3.4, label="Restormer-HSI (31-ch Native, Seed 42)")

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Training Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(*ylim)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(True, linestyle="--", alpha=0.38)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.95)

    # Zoomed inset for Epochs 12-30 showing exact convergence & peak behavior
    axins = inset_axes(ax, width="54%", height="42%", loc="center right", borderpad=1.6)
    axins.plot(epochs[11:], y_rgb[11:], "-o", color=c_rgb, lw=1.6, ms=3.0)
    axins.plot(epochs[11:], y_hsi[11:], "-s", color=c_hsi, lw=1.6, ms=3.0)

    # Highlight peaks inside inset
    i_rgb = int(np.argmax(y_rgb))
    i_hsi = int(np.argmax(y_hsi))
    axins.scatter([epochs[i_rgb]], [y_rgb[i_rgb]], color=c_rgb, s=46, zorder=5, edgecolor="white", lw=1.0)
    axins.scatter([epochs[i_hsi]], [y_hsi[i_hsi]], color=c_hsi, s=46, zorder=5, edgecolor="white", lw=1.0)

    axins.set_xlim(11.8, 30.5)
    axins.set_ylim(*inset_ylim)
    axins.set_xticks([12, 15, 18, 21, 24, 27, 30])
    axins.tick_params(labelsize=7.5)
    axins.grid(True, linestyle=":", alpha=0.45)
    axins.set_title("Epochs 12–30 (Zoomed)", fontsize=8.0, fontweight="bold", pad=3)

    # Compact peak labels inside inset
    axins.text(
        0.03, 0.92,
        f"RGB Peak Ep.{epochs[i_rgb]}: {y_rgb[i_rgb]:.4f} | Ep.30: {y_rgb[-1]:.4f}",
        transform=axins.transAxes, fontsize=6.8, fontweight="bold", color=c_rgb, va="top"
    )
    axins.text(
        0.03, 0.14,
        f"HSI Peak Ep.{epochs[i_hsi]}: {y_hsi[i_hsi]:.4f} | Ep.30: {y_hsi[-1]:.4f}",
        transform=axins.transAxes, fontsize=6.8, fontweight="bold", color="#b45309", va="bottom"
    )

plt.tight_layout(w_pad=2.2)
out_path = r"d:\RGBtoHSI\thesis_overleaf2\figures\training_curves_comparison_v4.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close()
print("Saved:", out_path)
