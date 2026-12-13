# videofem-api: app.py + recon işçisi (CPU). Kod çalışma anında /app'e salt-okunur bağlanır.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
RUN pip install numpy scipy opencv-python-headless pycolmap matplotlib pillow ultralytics transformers
RUN useradd -m -u 1000 app && mkdir -p /jobs /models && chown app:app /jobs /models
USER app
WORKDIR /app
ENV VIDEOFEM_RECON_WORKER=1 VIDEOFEM_RECON_DIR=/jobs VIDEOFEM_MODEL_DIR=/models \
    YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VIDEOFEM_RECON_THREADS=2 VIDEOFEM_RECON_SKIP=dense
EXPOSE 8000
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "8000"]
