FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY benchmark.py ./benchmark.py
COPY run_benchmark.sh ./run_benchmark.sh
COPY main.py ./main.py
COPY README.md ./README.md
COPY MODEL_CHOICES.md ./MODEL_CHOICES.md
COPY .env.example ./.env.example

RUN mkdir -p /app/data/sample_audio /app/results /app/models \
    && python -m app.sample_data --output /app/data/sample_audio

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
