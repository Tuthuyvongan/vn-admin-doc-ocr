"""Đo thời gian xử lý một trang cho từng cấu hình, chạy lần lượt khi máy rảnh.

Chạy:  python bench.py 20      (20 văn bản đầu của tập test)
Ra:    results/speed.json  {cấu hình: giây/trang trung bình, "n": số văn bản}
"""
import json
import statistics
import sys
from pathlib import Path

import ocr

ROOT = Path(__file__).parent
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
labels = [json.loads(l) for l in (ROOT / "data/labels.jsonl").open(encoding="utf8")][100:100 + n]
paths = [str(ROOT / f"data/images/{l['docid']}.png") for l in labels]

out = {"n": n}
for rec in ["paddle", "tesseract", "cascade", "vietocr"]:
    ocr._recognize = None
    if rec == "tesseract":
        ocr.use_tesseract()
    elif rec != "paddle":
        ocr.use_vietocr(cascade=rec == "cascade")
    ocr.read_doc(paths[0])                        # làm nóng: nạp mô hình, không tính giờ
    secs = [ocr.read_doc(p)["sec"] for p in paths]
    out[rec] = round(statistics.mean(secs), 2)
    print(rec, out[rec], "giây/trang")
(ROOT / "results/speed.json").write_text(json.dumps(out, indent=1), encoding="utf8")
