import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# exact n^n bootstrap percentile ci (5^5 = 3125 for 5 seeds)
def exact_bootstrap_ci(vals, ci=95.0):
    means = np.array([np.mean(c) for c in itertools.product(vals, repeat=len(vals))])
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.percentile(means, [alpha, 100.0 - alpha])
    return float(lo), float(hi)


def load_multiseed(path: Path):
    grouped = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["detector"], row["rule"])
            grouped[key][row["modality"]][int(row["seed"])] = (float(row["map50"]), float(row["map50_95"]))
    return grouped


def report_pair(title, rgb_map, hsi_map, seeds):
    r50 = np.array([rgb_map[s][0] for s in seeds])
    r95 = np.array([rgb_map[s][1] for s in seeds])
    h50 = np.array([hsi_map[s][0] for s in seeds])
    h95 = np.array([hsi_map[s][1] for s in seeds])
    d50, d95 = h50 - r50, h95 - r95

    print(f"[{title}] n={len(seeds)} seeds={seeds}")
    print(f"  rgb      mAP50={r50.mean():.4f} +- {r50.std(ddof=1):.4f} | mAP50:95={r95.mean():.4f} +- {r95.std(ddof=1):.4f}")
    print(f"  target   mAP50={h50.mean():.4f} +- {h50.std(ddof=1):.4f} | mAP50:95={h95.mean():.4f} +- {h95.std(ddof=1):.4f}")
    if len(seeds) == 5:
        c50 = exact_bootstrap_ci(d50)
        c95 = exact_bootstrap_ci(d95)
        print(f"  delta50  {d50.mean():+.4f} +- {d50.std(ddof=1):.4f}  ci=[{c50[0]:+.4f}, {c50[1]:+.4f}]")
        print(f"  delta95  {d95.mean():+.4f} +- {d95.std(ddof=1):.4f}  ci=[{c95[0]:+.4f}, {c95[1]:+.4f}]")
    else:
        print(f"  delta50  {d50.mean():+.4f} +- {d50.std(ddof=1):.4f}")
        print(f"  delta95  {d95.mean():+.4f} +- {d95.std(ddof=1):.4f}")
    print()


def main():
    g = load_multiseed(RESULTS_DIR / "stage2_voc2012_multiseed.csv")
    s5 = [42, 123, 456, 789, 999]

    # 5-seed paired results (table 3)
    report_pair("yolo11s best_epoch", g[("yolo11s", "best_epoch")]["rgb"], g[("yolo11s", "best_epoch")]["hsi"], s5)
    report_pair("faster_rcnn_v1 best_epoch", g[("faster_rcnn_v1", "best_epoch")]["rgb"], g[("faster_rcnn_v1", "best_epoch")]["hsi"], s5)
    report_pair("rtdetr_l epoch_30", g[("rtdetr_l", "epoch_30")]["rgb"], g[("rtdetr_l", "epoch_30")]["hsi"], s5)

    # 4-seed homogeneous uint8 sensitivity (excluding fp16 seed 42)
    report_pair("rtdetr_l uint8 sensitivity", g[("rtdetr_l", "epoch_30")]["rgb"], g[("rtdetr_l", "epoch_30")]["hsi"], [123, 456, 789, 999])

    # 3-seed repeated-rgb control
    s3 = [42, 123, 456]
    report_pair("rtdetr_l rep-rgb vs rgb", g[("rtdetr_l", "epoch_30")]["rgb"], g[("rtdetr_l", "epoch_30")]["repeated_rgb"], s3)
    report_pair("rtdetr_l hsi vs rep-rgb", g[("rtdetr_l", "epoch_30")]["repeated_rgb"], g[("rtdetr_l", "epoch_30")]["hsi"], s3)

    # 2-seed reconstructor comparison (table 4)
    print("[faster_rcnn_v1 reconstructor ablation (seeds 42, 123)]")
    by_rec = defaultdict(list)
    with (RESULTS_DIR / "stage2_reconstructor_ablation.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_rec[row["reconstructor"]].append((float(row["map50"]), float(row["map50_95"])))
    for name, vals in by_rec.items():
        a50 = np.array([v[0] for v in vals])
        a95 = np.array([v[1] for v in vals])
        print(f"  {name:<16} mAP50={a50.mean():.4f} +- {a50.std(ddof=1):.4f} | mAP50:95={a95.mean():.4f} +- {a95.std(ddof=1):.4f}")

    # per-class e1 - b2 check (table s6)
    with (RESULTS_DIR / "stage2_seed42_per_class_ap.csv").open(encoding="utf-8") as f:
        diffs = [float(r["e1_minus_b2"]) for r in csv.DictReader(f)]
    pos = sum(d > 0 for d in diffs)
    print(f"\n[seed 42 per-class e1 - b2] improved={pos}/{len(diffs)} | mean={np.mean(diffs):+.4f}")


if __name__ == "__main__":
    main()
