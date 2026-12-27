FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        libgl1 \
        libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-app.txt .

RUN python -m pip install \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install -r requirements-app.txt

RUN useradd --create-home --uid 10001 appuser

COPY --chown=appuser:appuser app/ ./app/

COPY --chown=appuser:appuser models/best_resnet18.pth ./models/
COPY --chown=appuser:appuser models/best_unet.pth ./models/
COPY --chown=appuser:appuser models/model_card.json ./models/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s \
    --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"

CMD ["python", "-m", "uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000"]