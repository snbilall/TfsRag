FROM python:3.11-slim

# Sistem bağımlılıkları
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev curl git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# (Opsiyonel) model cache klasörü
RUN mkdir -p /models
ENV TRANSFORMERS_CACHE=/models \
    HF_HOME=/models

COPY app.py indexer.py ./

EXPOSE 5080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5080"]
