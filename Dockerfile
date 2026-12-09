# Image cho HuggingFace Space (SDK docker, cổng 7860). Chạy thử: docker build -t ocr . && docker run -p 7860:7860 ocr
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# HF Space chạy bằng user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt \
    && pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user --no-deps vietocr==0.3.13 \
    && pip install --no-cache-dir --user einops prefetch_generator

# Weights VietOCR chính thức từ GitHub Releases của pbcquoc/vietocr
RUN mkdir -p models \
    && curl -fsSL -o models/vgg-transformer.pth https://github.com/pbcquoc/vietocr/releases/download/v0.3.2/vgg-transformer.pth \
    && curl -fsSL -o models/base.yml https://raw.githubusercontent.com/pbcquoc/vietocr/master/config/base.yml \
    && curl -fsSL -o models/vgg-transformer.yml https://raw.githubusercontent.com/pbcquoc/vietocr/master/config/vgg-transformer.yml

COPY --chown=user ocr.py app.py ./
COPY --chown=user static ./static
# Tải sẵn model PaddleOCR lúc build để request đầu không phải chờ
RUN python -c "import ocr"

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
