"""Chấm bước tìm khung chữ (text detection) trên các văn bản có lớp chữ.

PDF có lớp chữ cho sẵn toạ độ từng dòng: dùng làm nhãn khung, không phải gán tay.
Khớp khung dự đoán với khung nhãn theo IoU >= 0.5 (một-một, tham lam theo IoU lớn nhất),
rồi tính Precision, Recall, Hmean như chuẩn ICDAR.

Chạy:  python det_eval.py              (box_thresh, unclip_ratio mặc định)
       python det_eval.py --grid       thử nhiều box_thresh / unclip_ratio
Ra:    results/det_metrics.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pymupdf
import requests

ROOT = Path(__file__).parent
DPI = 200
TOP = 0.5          # cùng vùng với pipeline: nửa trên trang 1
IOU = 0.5


def gt_lines(pdf_bytes):
    """Khung từng dòng chữ trong lớp chữ trang 1, đổi sang pixel ở 200 DPI."""
    page = pymupdf.open(stream=pdf_bytes, filetype="pdf")[0]
    s = DPI / 72
    h = page.rect.height * s
    boxes = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            if "".join(sp["text"] for sp in l["spans"]).strip():
                x0, y0, x1, y1 = (v * s for v in l["bbox"])
                if y1 <= h * TOP:
                    boxes.append([x0, y0, x1, y1])
    return boxes


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def match(pred, gt):
    """Số cặp khớp một-một với IoU >= 0.5."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for v, i, j in pairs:
        if v < IOU:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); tp += 1
    return tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()

    import cv2
    from paddleocr import TextDetection

    labels = [json.loads(l) for l in (ROOT / "data/labels.jsonl").open(encoding="utf8")]
    docs = [l for l in labels if l["co_lop_chu"]]
    cache = ROOT / "data/pdf"
    cache.mkdir(exist_ok=True)
    data = []
    for d in docs:
        f = cache / f"{d['docid']}.pdf"
        if not f.exists():
            f.write_bytes(requests.get(d["pdf"], timeout=60).content)
        gt = gt_lines(f.read_bytes())
        img = cv2.imread(str(ROOT / f"data/images/{d['docid']}.png"))
        if gt and img is not None:
            data.append((d["docid"], gt, img[: int(img.shape[0] * TOP)]))
    print(f"{len(data)} văn bản có lớp chữ, {sum(len(g) for _, g, _ in data)} dòng nhãn")

    settings = [(0.6, 1.5)]
    if a.grid:
        settings = [(bt, ur) for bt in (0.4, 0.6, 0.8) for ur in (1.2, 1.5, 2.0)]
    results = []
    for bt, ur in settings:
        det = TextDetection(model_name="PP-OCRv5_mobile_det", box_thresh=bt, unclip_ratio=ur)
        tp = n_pred = n_gt = 0
        for _, gt, img in data:
            polys = det.predict(img, batch_size=1)[0].json["res"]["dt_polys"]
            pred = [[min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)] for q in polys]
            tp += match(pred, gt); n_pred += len(pred); n_gt += len(gt)
        p, r = tp / n_pred, tp / n_gt
        res = {"box_thresh": bt, "unclip_ratio": ur, "precision": round(p, 3), "recall": round(r, 3),
               "hmean": round(2 * p * r / (p + r), 3), "docs": len(data), "gt_lines": n_gt, "pred_boxes": n_pred}
        results.append(res)
        print(res)
    (ROOT / "results/det_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
