import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# iou between one box [4] and array [N, 4]
def iou_one(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float32)
    b = np.asarray(boxes, dtype=np.float32)
    box = np.asarray(box, dtype=np.float32)
    lt = np.maximum(box[:2], b[:, :2])
    rb = np.minimum(box[2:], b[:, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[:, 0] * wh[:, 1]
    a1 = max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)
    a2 = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    return inter / np.maximum(a1 + a2 - inter, 1e-12)


# greedy class-wise nms across multiple detector outputs (e1=0.70, f2=0.80, f3=0.60)
def class_wise_nms(rows, iou_thresh=0.70, min_conf=0.001, max_det=300):
    boxes, scores, classes = [], [], []
    for r in rows:
        b = np.asarray(r["boxes"], dtype=np.float32).reshape(-1, 4)
        s = np.asarray(r["scores"], dtype=np.float32)
        c = np.asarray(r["classes"], dtype=np.int64)
        keep = np.flatnonzero(s >= min_conf)
        boxes.extend(b[keep])
        scores.extend(s[keep])
        classes.extend(c[keep])

    if not scores:
        return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int64)

    kept = []
    for cls in np.unique(classes):
        ix = np.flatnonzero(classes == cls)
        ix = ix[np.argsort(-scores[ix], kind="stable")]
        while len(ix):
            top = int(ix[0])
            kept.append(top)
            if len(ix) == 1:
                break
            ov = iou_one(boxes[top], boxes[ix[1:]])
            ix = ix[1:][ov < iou_thresh]

    kept = np.asarray(kept, dtype=np.int64)
    kept = kept[np.argsort(-scores[kept], kind="stable")[:max_det]]
    return boxes[kept], scores[kept], classes[kept]


# confidence-weighted boxes fusion (f1, iou=0.55; bounded score in [0, 1])
def weighted_boxes_fusion(rows, iou_thresh=0.55, min_conf=0.001, max_det=300, weights=None):
    n_models = len(rows)
    w_list = [1.0] * n_models if weights is None else list(weights)
    w_sum = float(sum(w_list))

    # gather weighted boxes
    items = []
    for mi, r in enumerate(rows):
        b = np.asarray(r["boxes"], dtype=np.float32).reshape(-1, 4)
        s = np.asarray(r["scores"], dtype=np.float32)
        c = np.asarray(r["classes"], dtype=np.int64)
        for bi, si, ci in zip(b, s, c):
            if si >= min_conf:
                items.append((float(si * w_list[mi]), int(ci), bi, float(w_list[mi])))

    if not items:
        return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)

    items.sort(key=lambda z: -z[0])
    out_b, out_s, out_c = [], [], []

    # cluster per class
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it[1]].append(it)

    for cls, cls_items in by_cls.items():
        clusters = []
        weighted_boxes = []
        for score, _, box, weight in cls_items:
            if not weighted_boxes:
                clusters.append([(score, box, weight)])
                weighted_boxes.append(box.copy())
                continue
            ious = iou_one(box, np.asarray(weighted_boxes, dtype=np.float32))
            best_i = int(np.argmax(ious))
            if ious[best_i] >= iou_thresh:
                clusters[best_i].append((score, box, weight))
                sc_arr = np.asarray([q[0] for q in clusters[best_i]], dtype=np.float32)
                bx_arr = np.asarray([q[1] for q in clusters[best_i]], dtype=np.float32)
                weighted_boxes[best_i] = (bx_arr * sc_arr[:, None]).sum(axis=0) / np.maximum(sc_arr.sum(), 1e-12)
            else:
                clusters.append([(score, box, weight)])
                weighted_boxes.append(box.copy())

        for cl, wb in zip(clusters, weighted_boxes):
            # solovyev wbf scaling: mean score * min(cluster_weight, total_weight) / total_weight
            w_cl = float(sum(q[2] for q in cl))
            avg_score = float(sum(q[0] for q in cl)) / max(w_cl, 1e-12)
            fused_score = avg_score * (min(w_cl, w_sum) / w_sum)
            out_b.append(wb)
            out_s.append(fused_score)
            out_c.append(cls)

    out_b = np.asarray(out_b, dtype=np.float32)
    out_s = np.asarray(out_s, dtype=np.float32)
    out_c = np.asarray(out_c, dtype=np.int64)
    order = np.argsort(-out_s, kind="stable")[:max_det]
    return out_b[order], out_s[order], out_c[order]


# 101-point interpolated ap matching ultralytics 8.4.174 compute_ap exactly
def ap101(rec, prec):
    rec = np.asarray(rec, dtype=np.float64)
    prec = np.asarray(prec, dtype=np.float64)
    end_rec = float(rec[-1]) if len(rec) else 1.0
    mrec = np.concatenate(([0.0], rec, [end_rec], [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


# mAP50 and mAP50:95 across classes (ultralytics matching & integration)
def compute_map(pred_by_class, gt_by_image, class_names):
    thresholds = np.arange(0.50, 0.951, 0.05)
    aps = np.zeros((len(class_names), len(thresholds)), dtype=np.float64)
    gt_counts = np.zeros(len(class_names), dtype=np.int64)

    for arr in gt_by_image.values():
        for c in arr["classes"]:
            gt_counts[int(c)] += 1

    for ci in range(len(class_names)):
        if not gt_counts[ci]:
            continue
        per_img = defaultdict(list)
        for score, img_id, box in pred_by_class[ci]:
            per_img[img_id].append((score, box))

        chunks = []
        for img_id, dets in per_img.items():
            dets.sort(key=lambda z: -z[0])
            sc = np.asarray([q[0] for q in dets], dtype=np.float32)
            bx = np.asarray([q[1] for q in dets], dtype=np.float32).reshape(-1, 4)
            gt = gt_by_image[img_id]
            gt_b = gt["boxes"][gt["classes"] == ci]

            if len(gt_b):
                lt = np.maximum(gt_b[:, None, :2], bx[None, :, :2])
                rb = np.minimum(gt_b[:, None, 2:], bx[None, :, 2:])
                wh = np.maximum(rb - lt, 0.0)
                inter = wh[:, :, 0] * wh[:, :, 1]
                a1 = np.maximum(gt_b[:, 2] - gt_b[:, 0], 0.0) * np.maximum(gt_b[:, 3] - gt_b[:, 1], 0.0)
                a2 = np.maximum(bx[:, 2] - bx[:, 0], 0.0) * np.maximum(bx[:, 3] - bx[:, 1], 0.0)
                ov = inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-12)
            else:
                ov = np.zeros((0, len(bx)), dtype=np.float32)

            tp_mat = np.zeros((len(bx), len(thresholds)), dtype=np.uint8)
            for ti, thr in enumerate(thresholds):
                pairs = np.argwhere(ov >= thr)
                if len(pairs):
                    if len(pairs) > 1:
                        pairs = pairs[np.argsort(-ov[pairs[:, 0], pairs[:, 1]], kind="stable")]
                        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
                        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
                    tp_mat[pairs[:, 1], ti] = 1
            chunks.append((sc, tp_mat))

        if not chunks:
            continue
        scores = np.concatenate([c[0] for c in chunks])
        tp_mat = np.concatenate([c[1] for c in chunks], axis=0)
        tp_mat = tp_mat[np.argsort(-scores, kind="stable")]

        for ti in range(len(thresholds)):
            tp = np.cumsum(tp_mat[:, ti], dtype=np.float64)
            fp = np.arange(1, len(tp) + 1, dtype=np.float64) - tp
            rec = tp / gt_counts[ci]
            prec = tp / np.maximum(tp + fp, 1e-12)
            aps[ci, ti] = ap101(rec, prec)

    return float(aps[:, 0].mean()), float(aps.mean()), aps


def load_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            img_id = r["id"]
            if img_id in rows:
                raise ValueError(f"duplicate image id in {path}: {img_id}")
            rows[img_id] = r
    return rows


# fail-closed check that both prediction files cover the exact same images and gt
def verify_alignment(ra, rb):
    if set(ra) != set(rb):
        only_a = sorted(set(ra) - set(rb))[:5]
        only_b = sorted(set(rb) - set(ra))[:5]
        raise ValueError(f"image id mismatch: only_a={only_a}, only_b={only_b}")
    for img_id in sorted(ra):
        ba = np.asarray(ra[img_id]["gt_boxes"], dtype=np.float32).reshape(-1, 4)
        bb = np.asarray(rb[img_id]["gt_boxes"], dtype=np.float32).reshape(-1, 4)
        ca = np.asarray(ra[img_id]["gt_classes"], dtype=np.int64)
        cb = np.asarray(rb[img_id]["gt_classes"], dtype=np.int64)
        if ba.shape != bb.shape or ca.shape != cb.shape or not np.allclose(ba, bb, atol=1e-4) or not np.array_equal(ca, cb):
            raise ValueError(f"ground-truth mismatch for image {img_id}")


# quick sanity test without external prediction files
def self_test():
    # exact ultralytics 8.4.174 compute_ap parity checks
    assert abs(ap101([0.5], [1.0]) - 0.495) < 1e-9
    assert abs(ap101([1.0], [1.0]) - 0.995) < 1e-9

    # wbf score stays bounded in [0, 1] with 3 overlapping boxes from 1 model and empty model 2
    r_dup = {"boxes": [[10, 10, 50, 50]] * 3, "scores": [0.90, 0.90, 0.90], "classes": [0, 0, 0]}
    r_empty = {"boxes": [], "scores": [], "classes": []}
    _, s_dup, _ = weighted_boxes_fusion([r_dup, r_empty], iou_thresh=0.55)
    assert len(s_dup) == 1 and 0.0 <= float(s_dup[0]) <= 1.0, f"unbounded wbf score: {s_dup}"

    # nms & wbf basic fusion + map
    r1 = {"boxes": [[10, 10, 50, 50], [100, 100, 140, 140]], "scores": [0.90, 0.40], "classes": [0, 1]}
    r2 = {"boxes": [[11, 11, 51, 51], [200, 200, 250, 250]], "scores": [0.85, 0.80], "classes": [0, 0]}
    b_n, s_n, c_n = class_wise_nms([r1, r2], iou_thresh=0.70)
    b_w, s_w, c_w = weighted_boxes_fusion([r1, r2], iou_thresh=0.55)
    assert len(b_n) == 3 and len(b_w) == 3

    gt = {"img1": {"boxes": np.array([[10, 10, 50, 50], [100, 100, 140, 140], [200, 200, 250, 250]], np.float32), "classes": np.array([0, 1, 0], np.int64)}}
    pred = [[], []]
    for bx, sc, cl in zip(b_n, s_n, c_n):
        pred[int(cl)].append((float(sc), "img1", bx))
    m50, m95, _ = compute_map(pred, gt, ["c0", "c1"])
    assert abs(m50 - 0.995) < 1e-6 and abs(m95 - 0.995) < 1e-6
    print(f"self_test ok | ap101(0.5)=0.495 ap101(1.0)=0.995 | wbf_dup_score={s_dup[0]:.4f} | nms={len(b_n)} wbf={len(b_w)} mAP50={m50:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_a", type=Path, help="model a predictions (.jsonl or .jsonl.gz)")
    p.add_argument("--pred_b", type=Path, help="model b predictions (.jsonl or .jsonl.gz)")
    p.add_argument("--method", choices=["nms", "wbf"], default="nms")
    p.add_argument("--iou", type=float, default=None, help="defaults to 0.70 for nms and 0.55 for wbf")
    p.add_argument("--min_conf", type=float, default=0.001)
    p.add_argument("--max_det", type=int, default=300)
    p.add_argument("--num_classes", type=int, default=20)
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.pred_a or not args.pred_b:
        p.error("--pred_a and --pred_b required unless --self_test is set")

    iou = args.iou if args.iou is not None else (0.55 if args.method == "wbf" else 0.70)
    ra, rb = load_jsonl(args.pred_a), load_jsonl(args.pred_b)
    verify_alignment(ra, rb)
    ids = sorted(ra)
    names = [str(i) for i in range(args.num_classes)]
    gt = {i: {"boxes": np.asarray(ra[i]["gt_boxes"], np.float32).reshape(-1, 4), "classes": np.asarray(ra[i]["gt_classes"], np.int64)} for i in ids}
    pred = [[] for _ in range(args.num_classes)]

    fuse_fn = class_wise_nms if args.method == "nms" else weighted_boxes_fusion
    for img_id in ids:
        b, s, c = fuse_fn([ra[img_id], rb[img_id]], iou_thresh=iou, min_conf=args.min_conf, max_det=args.max_det)
        for bx, sc, cl in zip(b, s, c):
            pred[int(cl)].append((float(sc), img_id, bx))

    m50, m95, _ = compute_map(pred, gt, names)
    print(f"{args.method} (iou={iou}) | n={len(ids)} | mAP50={m50:.4f} | mAP50:95={m95:.4f}")


if __name__ == "__main__":
    main()
