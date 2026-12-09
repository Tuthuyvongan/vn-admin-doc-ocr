"""Chấm pipeline trên data/labels.jsonl.

Chạy:  python eval.py               chấm tập test (văn bản thứ 101 trở đi)
       python eval.py --dev         chấm tập dev (100 văn bản đầu, dùng để chỉnh luật)
       python eval.py --rec vietocr chấm với model đọc chữ VietOCR thay cho PaddleOCR
       python eval.py --rec cascade PaddleOCR đọc hết, VietOCR đọc lại vùng đầu trang + trích yếu

Kết quả OCR thô được cache ở results/rows_<rec>.jsonl: chỉnh luật trong ocr.extract rồi chạy lại là ra số ngay.
Ra:    results/preds_<rec>_<tập>.csv (từng văn bản, để phân tích lỗi) và in bảng metrics.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import jiwer

ROOT = Path(__file__).parent
DEV_SIZE = 100


def key_so(s):
    return re.sub(r"\s+", "", s).upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--rec", default="paddle", choices=["paddle", "vietocr", "cascade", "tesseract"])
    a = ap.parse_args()

    import ocr
    if a.rec == "tesseract":
        ocr.use_tesseract()
    elif a.rec != "paddle":
        ocr.use_vietocr(cascade=a.rec == "cascade")
    labels = [json.loads(l) for l in (ROOT / "data/labels.jsonl").open(encoding="utf8")]
    labels = labels[:DEV_SIZE] if a.dev else labels[DEV_SIZE:]

    cache_file = ROOT / f"results/rows_{a.rec}.jsonl"
    cache_file.parent.mkdir(exist_ok=True)
    cache = {}
    if cache_file.exists():
        for l in cache_file.open(encoding="utf8"):
            r = json.loads(l)
            cache[r["docid"]] = r

    preds = []
    for i, lb in enumerate(labels, 1):
        d = lb["docid"]
        if d not in cache:
            r = ocr.read_doc(str(ROOT / f"data/images/{d}.png"))
            cache[d] = {"docid": d, "rows": r["rows"], "n_box": len(r["polys"]), "sec": r["sec"]}
            with cache_file.open("a", encoding="utf8") as f:
                f.write(json.dumps(cache[d], ensure_ascii=False) + "\n")
            print(f"{i}/{len(labels)} {d} {r['sec']:.1f}s")
        p = ocr.extract(cache[d]["rows"])
        gt_ty = ocr.norm(re.sub(r"^V/v\.?\s*", "", lb["trich_yeu"]))
        preds.append({
            "docid": d, "loai": lb["loai"], "sec": round(cache[d]["sec"], 2),
            "so_gt": lb["so_ky_hieu"], "so_pred": p["so_ky_hieu"], "so_ok": key_so(p["so_ky_hieu"]) == key_so(lb["so_ky_hieu"]),
            "so_ok_bare": ocr.bare(key_so(p["so_ky_hieu"])) == ocr.bare(key_so(lb["so_ky_hieu"])),
            "ngay_gt": lb["ngay"], "ngay_pred": p["ngay"], "ngay_ok": p["ngay"] == lb["ngay"],
            "ty_gt": gt_ty, "ty_pred": p["trich_yeu"],
            # CER cắt ở 1: đoán rỗng hoặc lạc đề không được phạt quá 100%
            "ty_cer": min(1.0, jiwer.cer(gt_ty.lower(), p["trich_yeu"].lower())) if gt_ty else 0.0,
            "ty_cer_bare": min(1.0, jiwer.cer(ocr.bare(gt_ty), ocr.bare(p["trich_yeu"]))) if gt_ty else 0.0,
        })

    name = f"{a.rec}_{'dev' if a.dev else 'test'}"
    with (ROOT / f"results/preds_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=preds[0].keys())
        w.writeheader()
        w.writerows(preds)

    n = len(preds)
    avg = lambda k: sum(p[k] for p in preds) / n
    print(f"\n== {name}: {n} văn bản ==")
    print(f"Số ký hiệu đúng hoàn toàn : {avg('so_ok'):.1%}   (bỏ dấu, Đ=D: {avg('so_ok_bare'):.1%})")
    print(f"Ngày ban hành đúng        : {avg('ngay_ok'):.1%}")
    print(f"Trích yếu CER             : {avg('ty_cer'):.3f}   (bỏ dấu: {avg('ty_cer_bare'):.3f})")
    print(f"Trích yếu CER < 0.1       : {sum(p['ty_cer'] < 0.1 for p in preds) / n:.1%}")
    print(f"Thời gian / trang         : {avg('sec'):.1f} giây")


if __name__ == "__main__":
    main()
