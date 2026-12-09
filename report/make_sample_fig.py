"""Hình minh hoạ cho báo cáo: ảnh văn bản mẫu có khung chữ PaddleOCR và 3 vùng trường cần trích.

Chạy trong paddleenv:  python report/make_sample_fig.py
Ra: report/fig/sample_boxes.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ocr  # noqa: E402

OUT = ROOT / "report/fig"
OUT.mkdir(parents=True, exist_ok=True)

r = ocr.read_doc(str(ROOT / "static/samples/212946.png"))
img = r["img"].copy()
for p in r["polys"]:
    cv2.polylines(img, [np.int32(p)], True, (148, 136, 13), 2)   # teal (BGR)
# tô đậm đúng các ô chứa trường cần trích: số, ngày, trích yếu
for p, text in zip(r["polys"], r["texts"]):
    if any(k in text for k in ("QĐ-BTC", "tháng", "Ban hành", "Chin l", "Chiến l")) and not ocr.is_stamp(text):
        cv2.polylines(img, [np.int32(p)], True, (0, 120, 240), 4)  # cam
h = img.shape[0]
img = img[: int(h * 0.62)]   # đủ tới hết trích yếu
cv2.imwrite(str(OUT / "sample_boxes.png"), img)
print("ok", img.shape, r["fields"])
