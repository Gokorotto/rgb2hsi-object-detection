import numpy as np

np.random.seed(42)

def bootstrap_ci(data, n_boot=10000, ci=95):
    boot_means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_boot)]
    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    return lower, upper

def report_group(name, rgb50, rgb95, hsi50, hsi95):
    d50 = hsi50 - rgb50
    d95 = hsi95 - rgb95
    ci50 = bootstrap_ci(d50)
    ci95 = bootstrap_ci(d95)
    print(f"=== {name} (n={len(rgb50)}) ===")
    print(f"RGB mAP50:    {rgb50.mean():.4f} +- {rgb50.std(ddof=1):.4f}  (exact: {rgb50.mean():.5f} +- {rgb50.std(ddof=1):.5f})")
    print(f"RGB mAP50-95: {rgb95.mean():.4f} +- {rgb95.std(ddof=1):.4f}  (exact: {rgb95.mean():.5f} +- {rgb95.std(ddof=1):.5f})")
    print(f"HSI mAP50:    {hsi50.mean():.4f} +- {hsi50.std(ddof=1):.4f}  (exact: {hsi50.mean():.5f} +- {hsi50.std(ddof=1):.5f})")
    print(f"HSI mAP50-95: {hsi95.mean():.4f} +- {hsi95.std(ddof=1):.4f}  (exact: {hsi95.mean():.5f} +- {hsi95.std(ddof=1):.5f})")
    print(f"Paired Delta mAP50:    {d50.mean():+.4f} +- {d50.std(ddof=1):.4f}  95% CI: [{ci50[0]:+.4f}, {ci50[1]:+.4f}]")
    print(f"Paired Delta mAP50-95: {d95.mean():+.4f} +- {d95.std(ddof=1):.4f}  95% CI: [{ci95[0]:+.4f}, {ci95[1]:+.4f}]")
    print()

# 1. YOLO11s (best checkpoint)
yolo_rgb50 = np.array([0.71099, 0.71428, 0.71752, 0.71566, 0.71567])
yolo_rgb95 = np.array([0.52809, 0.53138, 0.53538, 0.53362, 0.53343])
yolo_hsi50 = np.array([0.69127, 0.69345, 0.69472, 0.69313, 0.68625])
yolo_hsi95 = np.array([0.51087, 0.50985, 0.51344, 0.50967, 0.50530])
report_group("YOLO11s (Best Epoch)", yolo_rgb50, yolo_rgb95, yolo_hsi50, yolo_hsi95)

# 2. Faster R-CNN (best checkpoint)
frcnn_rgb50 = np.array([0.665427, 0.670662, 0.667645, 0.670174, 0.667735])
frcnn_rgb95 = np.array([0.434600, 0.437848, 0.438741, 0.439696, 0.433844])
frcnn_hsi50 = np.array([0.651420, 0.645739, 0.646183, 0.644503, 0.647121])
frcnn_hsi95 = np.array([0.421628, 0.418801, 0.416607, 0.417402, 0.417202])
report_group("Faster R-CNN (Best Epoch)", frcnn_rgb50, frcnn_rgb95, frcnn_hsi50, frcnn_hsi95)

# 3. RT-DETR-l (Epoch 30 CSV)
rtdetr_rgb50 = np.array([0.774640, 0.784930, 0.782500, 0.778710, 0.784970])
rtdetr_rgb95 = np.array([0.608980, 0.614320, 0.614220, 0.611030, 0.617210])
rtdetr_hsi50 = np.array([0.769640, 0.738840, 0.741720, 0.736880, 0.739870])
rtdetr_hsi95 = np.array([0.601930, 0.568570, 0.573370, 0.567040, 0.570850])
report_group("RT-DETR-l (Epoch 30 CSV)", rtdetr_rgb50, rtdetr_rgb95, rtdetr_hsi50, rtdetr_hsi95)

# 4. Repeated-RGB (3 seeds: 42, 123, 456) vs RGB & HSI (Epoch 30)
rep_50 = np.array([0.768400, 0.772190, 0.761910])
rep_95 = np.array([0.599300, 0.601230, 0.591910])
rgb3_50 = rtdetr_rgb50[:3]
rgb3_95 = rtdetr_rgb95[:3]
hsi3_50 = rtdetr_hsi50[:3]
hsi3_95 = rtdetr_hsi95[:3]

print("=== Repeated-RGB Control (3 seeds: 42, 123, 456, Epoch 30) ===")
print(f"Rep-RGB mAP50:    {rep_50.mean():.4f} +- {rep_50.std(ddof=1):.4f}")
print(f"Rep-RGB mAP50-95: {rep_95.mean():.4f} +- {rep_95.std(ddof=1):.4f}")
d_rep_rgb50 = rep_50 - rgb3_50
d_rep_rgb95 = rep_95 - rgb3_95
print(f"Rep-RGB - RGB (3 seeds) mAP50:    {d_rep_rgb50.mean():+.4f} +- {d_rep_rgb50.std(ddof=1):.4f}")
print(f"Rep-RGB - RGB (3 seeds) mAP50-95: {d_rep_rgb95.mean():+.4f} +- {d_rep_rgb95.std(ddof=1):.4f}")
d_hsi_rep50 = hsi3_50 - rep_50
d_hsi_rep95 = hsi3_95 - rep_95
print(f"HSI - Rep-RGB (3 seeds) mAP50:    {d_hsi_rep50.mean():+.4f} +- {d_hsi_rep50.std(ddof=1):.4f}")
print(f"HSI - Rep-RGB (3 seeds) mAP50-95: {d_hsi_rep95.mean():+.4f} +- {d_hsi_rep95.std(ddof=1):.4f}")

# Also Repeated-RGB best epoch (3 seeds)
rep_best50 = np.array([0.771620, 0.774030, 0.768360])
rep_best95 = np.array([0.601390, 0.604290, 0.596390])
print(f"\nRep-RGB (Best Epoch, 3 seeds) mAP50:    {rep_best50.mean():.4f} +- {rep_best50.std(ddof=1):.4f}")
print(f"Rep-RGB (Best Epoch, 3 seeds) mAP50-95: {rep_best95.mean():.4f} +- {rep_best95.std(ddof=1):.4f}")
