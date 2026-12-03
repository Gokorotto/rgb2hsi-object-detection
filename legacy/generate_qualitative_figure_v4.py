import os
import sys
import numpy as np
import torch
from PIL import Image
from skimage.transform import resize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"d:\RGBtoHSI")
from models import create_model, available_models

print("Available models:", available_models())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test_rgb_path = r"d:\RGBtoHSI\data\test\rgb\ARAD_HS_0451.png"
test_hsi_path = r"d:\RGBtoHSI\data\test\hsi\ARAD_HS_0451.npy"

img_pil = Image.open(test_rgb_path).convert("RGB").resize((256, 256), Image.BICUBIC)
input_rgb = np.array(img_pil).astype(np.float32) / 255.0
img_tensor = torch.from_numpy(input_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)

gt_hsi = np.load(test_hsi_path).astype(np.float32)
gt_hsi = resize(gt_hsi, (256, 256, 7), order=1, preserve_range=True, anti_aliasing=True).transpose(2, 0, 1)

def get_pseudo_rgb(hsi_cube):
    # Match generate_thesis_figures.py band selection (R=band 5, G=band 3, B=band 1)
    r = hsi_cube[5]
    g = hsi_cube[3]
    b = hsi_cube[1]
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)

gt_pseudo = get_pseudo_rgb(gt_hsi)

candidates = [
    ("U-Net\n(CNN)", "unet", r"d:\RGBtoHSI\checkpoints\unet\best_model.pth"),
    ("HSCNN\n(CNN)", "hscnn", r"d:\RGBtoHSI\checkpoints\hscnn\best_model.pth"),
    ("HSI-Mamba\n(SSM)", "mamba", r"d:\RGBtoHSI\checkpoints\mamba_gold\best_model.pth"),
    ("AWAN-Large\n(Attention)", "awan_large", r"d:\RGBtoHSI\checkpoints\awan_large\best_model.pth"),
    ("MST-Large\n(Transformer)", "mst_large", r"d:\RGBtoHSI\checkpoints\mst_large\best_model.pth"),
    ("Restormer-Large\n(Transformer)", "restormer_large", r"d:\RGBtoHSI\checkpoints\restormer_large\best_model.pth"),
]

# Fallbacks if exact registry name differs
results = []
for label, mname, ckpt in candidates:
    if not os.path.exists(ckpt):
        print(f"Missing ckpt: {ckpt}")
        continue
    tried = [mname]
    if mname == "mamba":
        tried = ["hsi_mamba", "mamba", "hs_mamba", "ssm"]
    elif mname == "awan_large":
        tried = ["awan_large", "awan"]
    loaded = False
    for k in tried:
        if k not in available_models():
            continue
        try:
            model = create_model(k, in_ch=3, out_ch=7)
            sd = torch.load(ckpt, map_location=device, weights_only=False)
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            model.load_state_dict(sd)
            model.to(device).eval()
            with torch.no_grad():
                pred = model(img_tensor)[0].cpu().numpy()
            pred_rgb = get_pseudo_rgb(pred)
            err_map = np.mean(np.abs(pred - gt_hsi) / (gt_hsi + 1e-6), axis=0)
            mean_mrae = float(np.mean(err_map))
            results.append((label, pred_rgb, err_map, mean_mrae))
            print(f"Loaded {label.replace(chr(10),' ')} via {k}: scene MRAE = {mean_mrae:.4f}")
            loaded = True
            break
        except Exception as e:
            print(f"Failed {label.replace(chr(10),' ')} with {k}: {e}")
    if not loaded:
        print(f"Could not load {label.replace(chr(10),' ')}")

# Sort worst -> best by scene MRAE so visual progression is clean
results.sort(key=lambda x: x[3], reverse=True)

n_models = len(results)
fig, axes = plt.subplots(
    2, 1 + n_models,
    figsize=(2.45 * (1 + n_models) + 0.6, 5.45),
    gridspec_kw={"wspace": 0.06, "hspace": 0.24}
)

# Col 0: Reference images (top: Input RGB, bottom: Ground Truth HSI) -> NO BLANK HOLE!
axes[0, 0].imshow(input_rgb)
axes[0, 0].set_title("Input\n(RGB)", fontsize=10.5, fontweight="bold", pad=5)
axes[0, 0].axis("off")

axes[1, 0].imshow(gt_pseudo)
axes[1, 0].set_title("Ground Truth\n(Pseudo-RGB HSI)", fontsize=10.5, fontweight="bold", pad=5)
axes[1, 0].axis("off")

# Subtle divider box / spine accent for Reference column
for r in range(2):
    axes[r, 0].set_xticks([])
    axes[r, 0].set_yticks([])

im = None
for idx, (label, pred_rgb, err_map, mean_mrae) in enumerate(results):
    col = 1 + idx
    is_best = (idx == n_models - 1)
    title_color = "#1d4ed8" if is_best else "#111827"

    axes[0, col].imshow(pred_rgb)
    axes[0, col].set_title(label, fontsize=10.5, fontweight="bold", color=title_color, pad=5)
    axes[0, col].axis("off")

    im = axes[1, col].imshow(err_map, cmap="turbo", vmin=0.0, vmax=0.20)
    axes[1, col].set_title(f"MRAE: {mean_mrae:.4f}", fontsize=10.0, fontweight="bold" if is_best else "normal", color=title_color, pad=5)
    axes[1, col].axis("off")

# Clean colorbar on the right matching bottom row height
fig.subplots_adjust(left=0.01, right=0.925, top=0.89, bottom=0.02)
pos_bot = axes[1, -1].get_position()
cbar_ax = fig.add_axes([0.938, pos_bot.y0, 0.014, pos_bot.height])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("Pixel MRAE", fontsize=10, fontweight="bold")
cbar.ax.tick_params(labelsize=9)

out_path = r"d:\RGBtoHSI\thesis_overleaf2\figures\qualitative_comparison_v4.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close()
print("Saved:", out_path)
