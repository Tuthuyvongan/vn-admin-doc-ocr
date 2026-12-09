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
pip install -r requirements.txt
# VietOCR (cho --rec vietocr / cascade): cài không kéo thư viện phụ để không đè bản của Paddle
pip install --no-deps vietocr==0.3.13 && pip install einops prefetch_generator
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
mkdir models && curl -L -o models/vgg-transformer.pth https://github.com/pbcquoc/vietocr/releases/download/v0.3.2/vgg-transformer.pth
curl -L -o models/base.yml https://raw.githubusercontent.com/pbcquoc/vietocr/master/config/base.yml
curl -L -o models/vgg-transformer.yml https://raw.githubusercontent.com/pbcquoc/vietocr/master/config/vgg-transformer.yml
python crawl.py 212945 300          # tải 300 văn bản, ~15 phút
python eval.py --dev                # chấm tập dev (100 văn bản đầu, dùng để chỉnh luật)
python eval.py --rec cascade        # chấm tập test (paddle | tesseract | vietocr | cascade)
```

| File | Dùng để |
|---|---|
| `crawl.py` | Tải ảnh trang 1 và nhãn |
| `ocr.py` | Pipeline: tìm khung → đọc chữ → gom hàng → luật bắt trường theo Nghị định 30/2020 |
| `eval.py` | Metrics: số ký hiệu và ngày (đúng hoàn toàn), trích yếu (CER), thời gian/trang |
| `det_eval.py` | Chấm text detection (Precision, Recall, Hmean) với nhãn khung lấy từ lớp chữ PDF |
| `bench.py` | Đo giây/trang của từng cấu hình khi máy rảnh |
| `app.py`, `static/` | Web app FastAPI: kéo thả ảnh/PDF, xem khung chữ, `/api/metrics` theo dõi lỗi và độ trễ |
| `deploy_colab.ipynb` | Chạy web app trên Google Colab qua Cloudflare tunnel |
| `report/`, `video/` | Script sinh báo cáo DOCX/PDF và video demo |

## Kết quả

Tập test: 205 văn bản không dùng khi chỉnh luật. Số ký hiệu và ngày tính đúng hoàn toàn; trích yếu tính CER (càng thấp càng tốt).

| Cấu hình | Số ký hiệu | Ngày | Trích yếu CER | CER < 0,1 |
|---|---|---|---|---|
| PaddleOCR latin | 44,4% | 55,6% | 0,392 | 2,4% |
| Tesseract 5 + vie | 38,5% | 31,7% | 0,282 | 57,1% |
| Cascade (PaddleOCR + VietOCR đọc lại vùng cần trích) | 69,3% | 64,4% | 0,258 | 56,1% |

Tập dev (100 văn bản): VietOCR đọc cả trang và cascade cho kết quả như nhau (số 82% / 81%, ngày 92%, CER 0,111), cascade nhanh hơn khoảng 2,3 lần (9,0 so với 20,6 giây/trang khi máy rảnh).
Text detection PP-OCRv5_mobile_det: Hmean 0,845 (IoU ≥ 0,5, 58 văn bản có lớp chữ).
Tập test có 36 văn bản hợp nhất, ghi số và ngày ở trang cuối nên kéo điểm xuống; chi tiết trong báo cáo.

## Demo

- Máy mình: `python -m uvicorn app:app --port 7860` rồi mở http://localhost:7860
- Google Colab: mở `deploy_colab.ipynb`, chạy lần lượt các ô; ô cuối in địa chỉ `trycloudflare.com` để mở giao diện.
