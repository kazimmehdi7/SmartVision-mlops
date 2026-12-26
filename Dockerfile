FROM python:3.12-slim

# Libraries that OpenCV loads at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU builds of PyTorch are several GB smaller than the default CUDA builds
COPY requirements.txt .
RUN grep -E '^torch(vision)?==' requirements.txt > torch.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r torch.txt \
    && pip install --no-cache-dir -r requirements.txt

# Bake in the default weights so the container starts offline with a known model.
# 755 because the mode also applies to the models directory this creates.
ADD --chmod=755 --checksum=sha256:f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36 \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt models/yolov8n.pt

COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir --no-deps .

RUN useradd --create-home app && mkdir uploads && chown app uploads
USER app
ENV YOLO_CONFIG_DIR=/tmp

EXPOSE 8000
HEALTHCHECK --start-period=60s CMD \
    ["python", "-c", "import urllib.request as r; r.urlopen('http://localhost:8000/health', timeout=3)"]

CMD ["uvicorn", "smartvision.api:create_app", "--factory", "--host", "0.0.0.0", \
     "--timeout-graceful-shutdown", "5"]
