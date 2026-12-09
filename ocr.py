"""Đọc số ký hiệu, ngày ban hành, trích yếu từ ảnh trang 1 văn bản hành chính.

Quy trình (theo Buổi 20–21): cắt nửa trên trang → PaddleOCR tìm khung → đọc chữ từng khung
→ gom hàng → luật theo thể thức Nghị định 30/2020 để bắt từng trường.

Dùng:  from ocr import read_doc;  read_doc("data/images/212946.png")
Chạy:  python ocr.py anh1.png anh2.png
"""
import re
import sys
import time
import unicodedata

import cv2
import numpy as np
from paddleocr import TextDetection, TextRecognition

TOP = 0.5            # số, ngày, trích yếu luôn nằm ở nửa trên trang 1
DET_MODEL = "PP-OCRv5_mobile_det"
REC_MODEL = "latin_PP-OCRv5_mobile_rec"
det = TextDetection(model_name=DET_MODEL)
rec = TextRecognition(model_name=REC_MODEL)

LOAI_RAW = ["QUYẾT ĐỊNH", "NGHỊ ĐỊNH", "NGHỊ QUYẾT", "THÔNG TƯ", "CHỈ THỊ", "LUẬT", "KẾ HOẠCH",
        "THÔNG BÁO", "BÁO CÁO", "CÔNG ĐIỆN", "QUY ĐỊNH", "HƯỚNG DẪN", "PHÁP LỆNH", "LỆNH", "TỜ TRÌNH"]


def crop_line(img, poly):
    """Khung 4 góc (có thể nghiêng) → ảnh chữ nhật nằm thẳng (Buổi 21)."""
    p = np.float32(poly)
    w = int(max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[3] - p[2])))
    h = int(max(np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2])))
    M = cv2.getPerspectiveTransform(p, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def group_rows(texts, polys):
    """Xếp khung thành hàng từ trên xuống, trong hàng từ trái sang phải (Buổi 21)."""
    P = np.array(polys, float)
    angle = np.median(np.arctan2(P[:, 1, 1] - P[:, 0, 1], P[:, 1, 0] - P[:, 0, 0]))
    center = P.mean(axis=1)
    u = center @ [np.cos(angle), np.sin(angle)]
    v = center @ [-np.sin(angle), np.cos(angle)]
    h = np.linalg.norm(P[:, 3] - P[:, 0], axis=1)
    rows = []
    for i in np.argsort(v):
        if rows and abs(v[i] - v[rows[-1][-1]]) < h[i] / 2:
            rows[-1].append(i)
        else:
            rows.append([i])
    return [[texts[i] for i in sorted(r, key=lambda i: u[i])] for r in rows]


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def bare(s):
    """Bỏ dấu, in hoa: so khớp chịu được lỗi dấu của OCR ("QUYÉT DINH" vẫn là QUYẾT ĐỊNH)."""
    s = unicodedata.normalize("NFD", s.replace("Đ", "D").replace("đ", "d"))
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).upper().split())


LOAI = {bare(x) for x in LOAI_RAW}


def extract(rows):
    """Hàng chữ (mỗi hàng là list ô) → dict 3 trường. Không bắt được thì để chuỗi rỗng."""
    lines = [norm(" ".join(r)) for r in rows]
    out = {"so_ky_hieu": "", "ngay": "", "trich_yeu": ""}

    for l in lines:
        m = re.search(r"\bS[ốôoó6ô]\s*[:;.,]?\s*([0-9A-Za-zĐđ][0-9A-Za-zĐđ/\-. ]*)", l)   # OCR hay đọc "Số" thành "S6"
        if m and "/" in m.group(1):
            out["so_ky_hieu"] = re.sub(r"\s+", "", m.group(1)).strip(".-")
            break
    for l in lines:
        m = re.search(r"ngày\s*(\d{1,2})\D{0,3}tháng\s*(\d{1,2})\D{0,3}năm\s*(\d{4})", l, re.I)
        if m:
            d, mo, y = m.groups()
            out["ngay"] = f"{int(d):02d}-{int(mo):02d}-{y}"
            break

    # Công văn: trích yếu nằm dưới số, bắt đầu bằng "V/v", hết ở "Kính gửi"
    for i, l in enumerate(lines):
        m = re.search(r"\bV/v\b\.?\s*(.*)", l)
        if m:
            part = [m.group(1)] + [rows[j][0] for j in range(i + 1, min(i + 4, len(rows)))]
            out["trich_yeu"] = re.split(r"Kính g", norm(" ".join(part)), flags=re.I)[0].strip(" .;")
            return out

    # Văn bản khác: tên loại in hoa, trích yếu là các dòng ngay dưới, hết ở "Căn cứ" hoặc dòng in hoa (chức danh).
    # Dấu "ĐẾN" của văn thư hay nằm bên trái cùng hàng, nên xét từng ô và lấy ô phải nhất.
    for i, r in enumerate(rows):
        if i > 1 and any(bare(c.strip(": ")) in LOAI for c in r):
            part = []
            for r2 in rows[i + 1:i + 5]:
                l2 = norm(r2[-1])
                if l2.lower().startswith(("căn cứ", "căn cú")) or (l2.isupper() and len(l2) > 4) or not re.search(r"\w", l2):
                    break
                part.append(l2)
            out["trich_yeu"] = norm(" ".join(part))
            break
    return out


def read_doc(path_or_img):
    """Ảnh trang 1 → (dict trường, list hàng chữ, polys, ảnh nửa trên, số giây)."""
    img = cv2.imread(path_or_img) if isinstance(path_or_img, str) else path_or_img
    img = img[: int(img.shape[0] * TOP)]
    t = time.time()
    polys = det.predict(img, batch_size=1)[0].json["res"]["dt_polys"]
    if len(polys) == 0:
        return {"so_ky_hieu": "", "ngay": "", "trich_yeu": ""}, [], [], img, time.time() - t
    texts = [o.json["res"]["rec_text"] for o in rec.predict([crop_line(img, p) for p in polys], batch_size=16)]
    rows = group_rows(texts, polys)
    return extract(rows), rows, polys, img, time.time() - t


if __name__ == "__main__":
    for p in sys.argv[1:]:
        fields, rows, _, _, sec = read_doc(p)
        print(p, f"{sec:.1f}s", fields)
