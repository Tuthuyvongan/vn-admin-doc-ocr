# vn-admin-doc-ocr

Đọc **số ký hiệu, ngày ban hành, trích yếu** từ ảnh scan trang 1 văn bản hành chính Việt Nam.
Đồ án cuối khóa ML06: text detection + text recognition (PaddleOCR PP-OCRv5, so sánh với VietOCR).

## Dữ liệu

Văn bản **công khai** trên vanban.chinhphu.vn. Nhãn lấy tự động từ metadata của trang (số ký hiệu, ngày, loại, cơ quan, trích yếu), không gán tay.
Ảnh không đưa vào repo; chạy `crawl.py` để tải lại.

## Chạy

Python 3.10–3.13.

```bash
py -3.11 -m venv paddleenv
paddleenv\Scripts\activate          # macOS: source paddleenv/bin/activate
pip install -r requirements.txt pymupdf requests jiwer
python crawl.py 212945 300          # tải 300 văn bản, ~15 phút
python eval.py --dev                # chấm tập dev (100 văn bản đầu, dùng để chỉnh luật)
python eval.py                      # chấm tập test
```

| File | Dùng để |
|---|---|
| `crawl.py` | Tải ảnh trang 1 và nhãn |
| `ocr.py` | Pipeline: tìm khung → đọc chữ → gom hàng → luật bắt trường theo Nghị định 30/2020 |
| `eval.py` | Metrics: số ký hiệu và ngày (đúng hoàn toàn), trích yếu (CER), thời gian/trang |

## Kết quả

Đang chạy.
