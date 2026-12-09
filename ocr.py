"""Đọc số ký hiệu, ngày ban hành, trích yếu từ ảnh trang 1 văn bản hành chính.

Quy trình (theo Buổi 20–21): cắt nửa trên trang → PaddleOCR tìm khung → đọc chữ từng khung
→ gom hàng → luật theo thể thức Nghị định 30/2020 để bắt từng trường.

Dùng:  from ocr import read_doc;  read_doc("data/images/212946.png")
Chạy:  python ocr.py anh1.png anh2.png
"""
import difflib
import os
import re
import shutil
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
    return [[texts[i] for i in r] for r in row_order(polys)]


def row_order(polys):
    """Chỉ số khung theo hàng: list hàng, mỗi hàng list chỉ số từ trái sang phải."""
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
    return [sorted(r, key=lambda i: u[i]) for r in rows]


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def bare(s):
    """Bỏ dấu, in hoa: so khớp chịu được lỗi dấu của OCR ("QUYÉT DINH" vẫn là QUYẾT ĐỊNH)."""
    s = unicodedata.normalize("NFD", s.replace("Đ", "D").replace("đ", "d"))
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).upper().split())


LOAI = {bare(x) for x in LOAI_RAW}


SO_RE = re.compile(r"([0-9A-Za-z]{1,5}(?: [0-9]{1,4})?)\s*/\s*((?:\d{4}\s*/\s*)?[A-ZĐ][A-Za-zĐđ0-9\-]*[A-Za-z0-9])")
NGAY_RE = re.compile(r"ngày\s*(\d{1,2})\D{0,3}tháng\s*(\d{1,2})\D{0,3}năm\s*(\d{4})", re.I)


def is_loai(cell):
    """So gần đúng: PaddleOCR latin hay bỏ hẳn chữ có dấu chồng ("QUYÉT ĐNH", "NGH QUYÉT")."""
    b = re.sub(r"[^A-Z ]", "", bare(cell)).strip()
    return b in LOAI or (len(b) >= 3 and any(difflib.SequenceMatcher(None, b, x).ratio() >= 0.85 for x in LOAI))


def is_stamp(cell):
    """Chữ trong dấu "ĐẾN" của văn thư: "Ngày: 27/02...", "Giờ:", "ĐẾN", hay chuỗi toàn dấu chấm."""
    b = bare(cell)
    return bool(re.match(r"^(NGAY|GIO|DEN|SO)\b\W", b + " ")) or cell.count(".") >= 4


def head_end_of(rows):
    """Phần đầu trang: từ đầu tới dòng tên loại / "Kính gửi" / "Căn cứ". Ngày và số chỉ tìm ở đây,
    vì phần "Căn cứ ..." bên dưới cũng đầy số hiệu và ngày tháng của văn bản khác."""
    return next((i for i, r in enumerate(rows) if i > 1 and (any(is_loai(c) for c in r)
                 or bare(r[0]).startswith(("KINH G", "CAN CU")))), min(len(rows), 10))


def extract(rows):
    """Hàng chữ (mỗi hàng là list ô) → dict 3 trường. Không bắt được thì để chuỗi rỗng."""
    out = {"so_ky_hieu": "", "ngay": "", "trich_yeu": ""}
    head_end = head_end_of(rows)
    head = rows[:head_end]

    for r in head:
        for c in r:
            m = SO_RE.search(c)
            if m and "ngày" not in c and "@" not in c:
                out["so_ky_hieu"] = (m.group(1) + "/" + m.group(2)).replace(" ", "")
                break
        if out["so_ky_hieu"]:
            break
    for r in head:
        m = NGAY_RE.search(" ".join(r))
        if m:
            d, mo, y = m.groups()
            out["ngay"] = f"{int(d):02d}-{int(mo):02d}-{y}"
            break

    # Công văn: trích yếu nằm dưới số, bắt đầu bằng "V/v", hết ở "Kính gửi"
    for i, r in enumerate(rows[:head_end + 1]):
        m = re.search(r"\bV/v\b\.?\s*(.*)", r[0])
        if m:
            part = [m.group(1)] + [rows[j][0] for j in range(i + 1, min(i + 4, len(rows)))]
            out["trich_yeu"] = re.split(r"Kính g", norm(" ".join(part)), flags=re.I)[0].strip(" .;")
            return out

    # Văn bản khác: tên loại in hoa, trích yếu là các dòng ngay dưới, hết ở "Căn cứ" hoặc dòng in hoa (chức danh).
    # Dấu "ĐẾN" của văn thư hay nằm bên trái cùng hàng, nên lấy ô phải nhất.
    if head_end < len(rows) and any(is_loai(c) for c in rows[head_end]):
        part = []
        for r2 in rows[head_end + 1:head_end + 5]:
            l2 = norm(r2[-1])
            if is_stamp(l2):
                continue
            if bare(l2).startswith("CAN CU") or (l2.isupper() and len(l2) > 4) or not re.search(r"\w", l2):
                break
            part.append(l2)
        out["trich_yeu"] = norm(" ".join(part))
    return out


MODELS = __import__("pathlib").Path(__file__).parent / "models"
_recognize = None   # None: dùng PaddleOCR rec; khác None: hàm list ảnh BGR → list chữ


CASCADE_EXTRA = 5   # số hàng sau dòng tên loại cũng đọc lại (đủ cho trích yếu 2–4 dòng)
_cascade = False


def cascade_pick(order, texts):
    """Chọn khung cho VietOCR đọc lại, dựa trên chữ PaddleOCR đã đọc: ứng viên số ký hiệu (có "/"),
    ứng viên ngày ("ngày/tháng/năm") ở đầu trang, khối "V/v" của công văn, dòng tên loại và các dòng trích yếu dưới nó."""
    rows = [[texts[i] for i in r] for r in order]
    he = head_end_of(rows)
    pick = []
    for k, r in enumerate(order[:he]):
        line = " ".join(rows[k])
        if "V/v" in line:                                   # công văn: V/v và tối đa 3 dòng sau
            pick += [i for rr in order[k:min(k + 4, he)] for i in rr]
            continue
        pick += [i for i in r if "/" in texts[i] and "@" not in texts[i]
                 or re.search(r"NGAY|THANG|NAM", bare(texts[i]))]
    pick += [i for r in order[he:he + 1 + CASCADE_EXTRA] for i in r]
    return list(dict.fromkeys(pick))                       # bỏ trùng, giữ thứ tự


def use_tesseract():
    """Đổi bước đọc chữ sang Tesseract 5 + gói vie (cách UseAICheckDocs đang dùng): mốc so sánh."""
    global _recognize, _cascade
    import pytesseract
    if os.name == "nt" and not shutil.which("tesseract"):
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    _cascade = False
    # psm 7: ảnh là đúng một dòng chữ, khớp với khung PaddleOCR cắt ra
    _recognize = lambda crops: [pytesseract.image_to_string(c[:, :, ::-1], lang="vie", config="--psm 7").strip() for c in crops]


def use_vietocr(cascade=False):
    """Đổi bước đọc chữ sang VietOCR vgg-transformer (weights từ GitHub Releases của pbcquoc/vietocr).
    cascade=True: PaddleOCR đọc hết trước, VietOCR chỉ đọc lại các khung ở đầu trang + trích yếu."""
    global _recognize, _cascade
    _cascade = cascade
    import yaml
    from PIL import Image
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
    cfg = {}
    for f in ["base.yml", "vgg-transformer.yml"]:
        cfg.update(yaml.safe_load((MODELS / f).read_text(encoding="utf8")))
    cfg["weights"] = str(MODELS / "vgg-transformer.pth")
    cfg["cnn"]["pretrained"] = False      # đã có weights đầy đủ, không tải backbone ImageNet
    cfg["device"] = "cpu"
    pred = Predictor(Cfg(cfg))
    _recognize = lambda crops: pred.predict_batch([Image.fromarray(c[:, :, ::-1]) for c in crops])


def read_doc(path_or_img):
    """Ảnh trang 1 (đường dẫn hoặc mảng BGR) → dict: fields, rows, polys, texts, img (nửa trên), sec."""
    img = cv2.imread(path_or_img) if isinstance(path_or_img, str) else path_or_img
    img = img[: int(img.shape[0] * TOP)]
    t = time.time()
    polys = det.predict(img, batch_size=1)[0].json["res"]["dt_polys"]
    if len(polys) == 0:
        return {"fields": extract([]), "rows": [], "order": [], "polys": [], "texts": [], "img": img, "sec": time.time() - t}
    crops = [crop_line(img, p) for p in polys]
    order = row_order(polys)
    if _recognize and not _cascade:
        texts = _recognize(crops)
    else:
        texts = [o.json["res"]["rec_text"] for o in rec.predict(crops, batch_size=16)]
        if _recognize:   # cascade: đọc lại bằng VietOCR chỉ vùng cần trích
            idx = cascade_pick(order, texts)
            for i, txt in zip(idx, _recognize([crops[i] for i in idx])):
                texts[i] = txt
    rows = [[texts[i] for i in r] for r in order]
    return {"fields": extract(rows), "rows": rows, "order": [i for r in order for i in r], "polys": polys, "texts": texts, "img": img, "sec": time.time() - t}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = read_doc(p)
        print(p, f"{r['sec']:.1f}s", r["fields"])
