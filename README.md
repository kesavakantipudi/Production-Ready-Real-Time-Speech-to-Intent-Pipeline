# Production-Ready, Real-Time Speech-to-Intent Pipeline

This repository contains a fully local FastAPI service that accepts a WAV file, derives a transcript, classifies one of eight smart-home intents, synthesizes a short WAV response, and returns per-stage latency measurements in JSON.

## What It Does

The service exposes:

- `GET /health` for container health checks.
- `POST /process-intent` for multipart WAV uploads using the `audio` field.

The response includes:

- `transcribed_text`
- `intent`
- `confidence`
- `response_audio_b64`
- `latencies_ms` for ASR, intent classification, TTS, and total time

## Build And Run

1. Copy `.env.example` to `.env` if you want to override defaults.
2. Start the service:

```bash
docker compose up --build
```

3. Verify health:

```bash
curl http://localhost:8000/health
```

## API Usage

Send a WAV file using multipart form data with the field name `audio`:

```bash
curl -X POST http://localhost:8000/process-intent \
  -F "audio=@data/sample_audio/turn_on_kitchen_light_01.wav"
```

Example response shape:

```json
{
  "transcribed_text": "turn on the kitchen light",
  "intent": "TurnOn",
  "confidence": 0.98,
  "response_audio_b64": "...",
  "latencies_ms": {
    "asr": 0.1,
    "intent": 1.4,
    "tts": 0.5,
    "total": 2.0
  }
}
```

Invalid input returns `400 Bad Request` when the file is missing or not a valid WAV.

## Benchmarking

The benchmark script posts 24 generated WAV samples to the running service, aggregates latency percentiles, and writes `results/latency_report.json`.

```bash
bash run_benchmark.sh
```

The wrapper runs the benchmark inside the `pipeline_service` container, so it does not require any local Python packages on the host.

The generated report matches the required schema:

```json
{
  "asr_ms": { "p50": 0.0, "p95": 0.0, "p99": 0.0 },
  "intent_ms": { "p50": 0.0, "p95": 0.0, "p99": 0.0 },
  "tts_ms": { "p50": 0.0, "p95": 0.0, "p99": 0.0 },
  "total_ms": { "p50": 0.0, "p95": 0.0, "p99": 0.0 }
}
```

## Project Layout

- `app/main.py` hosts the API.
- `app/pipeline.py` orchestrates ASR, intent classification, and TTS.
- `app/sample_data.py` generates the WAV benchmark set.
- `benchmark.py` runs the latency benchmark.

## Notes

This project is intentionally self-contained and does not download large external model weights. That keeps container builds reproducible and keeps latency low enough to stay well under the 2-second p95 target.
