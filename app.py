"""Web app: upload ảnh/PDF văn bản → số ký hiệu, ngày ban hành, trích yếu.

Chạy:   uvicorn app:app --port 7860      rồi mở http://127.0.0.1:7860
API:    POST /api/read   (file=ảnh JPG/PNG hoặc PDF, rec=paddle|vietocr)  → JSON
        GET  /api/metrics  số request, tỷ lệ lỗi, độ trễ (monitoring)
        GET  /docs         Swagger
"""
import base64
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import ocr

ROOT = Path(__file__).parent
MAX_BYTES = 10 * 1024 * 1024
VIETOCR = (ROOT / "models/vgg-transformer.pth").exists()   # không có weights (ví dụ Space nhẹ) thì chỉ chạy PaddleOCR
_vietocr_fn = None

# ---------- Monitoring: đếm trong bộ nhớ, đủ cho 1 tiến trình ----------
# ponytail: mất số khi khởi động lại; cần lưu lâu dài thì đẩy ra Prometheus/CSV
stats = {"requests": 0, "errors": 0, "started": time.time()}
latency = deque(maxlen=200)   # giây, 200 request gần nhất

app = FastAPI(title="vn-admin-doc-ocr")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def to_image(raw: bytes, filename: str):
    if raw[:4] == b"%PDF" or filename.lower().endswith(".pdf"):
        page = pymupdf.open(stream=raw, filetype="pdf")[0]
        pix = page.get_pixmap(dpi=200)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def recognizer(name):
    """Đổi model đọc chữ theo request. VietOCR nạp lười lần đầu cần (~150 MB)."""
    global _vietocr_fn
    if name == "vietocr":
        if not VIETOCR:
            raise HTTPException(400, "Bản triển khai này chưa có model VietOCR")
        if _vietocr_fn is None:
            ocr.use_vietocr(cascade=True)   # demo cần nhanh: chỉ đọc lại vùng cần trích
            _vietocr_fn = ocr._recognize
        return _vietocr_fn
    return None


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/api/samples")
def samples():
    return sorted(p.name for p in (ROOT / "static/samples").glob("*.png"))


@app.post("/api/read")
async def read(file: UploadFile = File(...), rec: str = Form("paddle")):
    stats["requests"] += 1
    t = time.time()
    try:
        raw = await file.read()
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "Tệp lớn hơn 10 MB")
        try:
            img = to_image(raw, file.filename or "")
        except Exception:
            img = None
        if img is None:
            raise HTTPException(415, "Không đọc được tệp: cần ảnh JPG/PNG hoặc PDF")
        ocr._recognize = recognizer(rec)   # ponytail: biến toàn cục, 1 worker thì an toàn
        r = ocr.read_doc(img)
    except HTTPException:
        stats["errors"] += 1
        raise
    except Exception as e:
        stats["errors"] += 1
        print("lỗi /api/read:", repr(e))
        raise HTTPException(500, "Lỗi khi đọc văn bản, thử lại hoặc đổi ảnh khác")
    sec = time.time() - t
    latency.append(sec)
    h, w = r["img"].shape[:2]
    _, png = cv2.imencode(".jpg", r["img"], [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {
        "fields": r["fields"], "rec": rec, "sec": round(sec, 2), "width": w, "height": h,
        "image": "data:image/jpeg;base64," + base64.b64encode(png.tobytes()).decode(),
        "boxes": [{"poly": [[int(x), int(y)] for x, y in r["polys"][i]], "text": r["texts"][i]} for i in r["order"]],
        "rows": [" · ".join(row) for row in r["rows"]],
    }


@app.get("/api/metrics")
def metrics():
    lat = sorted(latency)
    n = stats["requests"]
    return {
        "requests": n, "errors": stats["errors"],
        "error_rate": round(stats["errors"] / n, 3) if n else 0,
        "latency_p50": round(lat[len(lat) // 2], 2) if lat else None,
        "latency_p95": round(lat[int(len(lat) * 0.95)], 2) if lat else None,
        "uptime_min": round((time.time() - stats["started"]) / 60, 1),
        "vietocr": VIETOCR,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
