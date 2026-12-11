FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    ARGUS_STORAGE_DIR=/app/ml \
    ARGUS_DB_PATH=/app/ml/argus_echo.db \
    ARGUS_BUILD_INDEX_ON_STARTUP=true

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl nginx \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
COPY requirements.runtime.txt .
RUN pip install --upgrade pip \
    && pip install --retries 5 --timeout 120 -r requirements.runtime.txt

COPY . .

RUN mkdir -p /app/ml \
    && chmod -R a+rX /app \
    && chmod 777 /app/ml \
    && sed -i 's/\r$//' /app/docker/start.sh \
    && chmod +x /app/docker/start.sh

EXPOSE 8501 8000 7860

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["sh", "/app/docker/start.sh"]
