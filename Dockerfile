# ---------- frontend ----------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- backend ----------
FROM python:3.12-slim
# libGL/glib for OpenCV (pulled in by ultralytics); git because YOLOE installs its CLIP text encoder from GitHub
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# Default torch wheel works on both CPU and NVIDIA GPUs. For a smaller CPU-only image:
#   docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX_URL=""
COPY backend/requirements.txt .
RUN if [ -n "$TORCH_INDEX_URL" ]; then pip install --no-cache-dir torch torchvision --index-url "$TORCH_INDEX_URL"; fi \
    && pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
COPY --from=web /web/dist ./static
ENV LL_DATA_DIR=/data \
    LL_STATIC_DIR=/app/static \
    YOLO_CONFIG_DIR=/data/ultralytics \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8000
# Run from the weights folder: Ultralytics downloads checkpoints (and the YOLOE text encoder) into the
# working directory, so they persist in the /data volume across restarts.
CMD ["sh", "-c", "mkdir -p /data/weights && cd /data/weights && uvicorn app.main:app --app-dir /app --host 0.0.0.0 --port 8000"]
