FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HOME=/home/user \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

COPY requirements.txt .

RUN python -m pip install --upgrade pip setuptools wheel

RUN python -m pip install \
    torch==2.16.0+cpu \
    torchvision==0.29.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

RUN sed '/^torch==/d; /^torchvision==/d' requirements.txt \
    > /tmp/requirements-docker.txt

RUN python -m pip install -r /tmp/requirements-docker.txt

RUN python -m pip check

COPY --chown=user:user . .

RUN mkdir -p \
    /app/outputs \
    /app/data/videos \
    /app/models \
    /home/user/.config/Ultralytics \
    && chown -R user:user /app /home/user

USER user

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", \
    "--server.address=0.0.0.0", \
    "--server.port=8501", \
    "--server.headless=true"]