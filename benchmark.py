from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from time import sleep

import numpy as np
import requests

from app.sample_data import generate_sample_audio


def percentile_report(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    array = np.asarray(values, dtype=float)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def wait_for_health(service_url: str, timeout_seconds: float = 60.0) -> None:
    deadline = perf_counter() + timeout_seconds
    health_url = service_url.rstrip("/") + "/health"
    last_error: Exception | None = None
    while perf_counter() < deadline:
        try:
            response = requests.get(health_url, timeout=5)
            if response.status_code == 200:
                return
        except Exception as exc:  # pragma: no cover - diagnostic loop
            last_error = exc
        sleep(0.5)
    raise RuntimeError(f"Service did not become healthy: {last_error}")


def post_audio(service_url: str, audio_path: Path) -> dict:
    endpoint = service_url.rstrip("/") + "/process-intent"
    with audio_path.open("rb") as handle:
        response = requests.post(
            endpoint,
            files={"audio": (audio_path.name, handle, "audio/wav")},
            timeout=60,
        )
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the latency benchmark against the pipeline service.")
    parser.add_argument("--service-url", default=os.getenv("SERVICE_URL", "http://localhost:8000"))
    parser.add_argument("--sample-dir", default=os.getenv("SAMPLE_AUDIO_DIR", "data/sample_audio"))
    parser.add_argument("--results-dir", default=os.getenv("RESULTS_DIR", "results"))
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    sample_files = generate_sample_audio(sample_dir)
    if len(sample_files) < 20:
        raise RuntimeError("Benchmark requires at least 20 sample audio files")

    wait_for_health(args.service_url)

    warmup_file = sample_files[0]
    post_audio(args.service_url, warmup_file)

    asr_latencies: list[float] = []
    intent_latencies: list[float] = []
    tts_latencies: list[float] = []
    total_latencies: list[float] = []

    for audio_path in sample_files:
        payload = post_audio(args.service_url, audio_path)
        latencies = payload["latencies_ms"]
        asr_latencies.append(float(latencies["asr"]))
        intent_latencies.append(float(latencies["intent"]))
        tts_latencies.append(float(latencies["tts"]))
        total_latencies.append(float(latencies["total"]))

    report = {
        "asr_ms": percentile_report(asr_latencies),
        "intent_ms": percentile_report(intent_latencies),
        "tts_ms": percentile_report(tts_latencies),
        "total_ms": percentile_report(total_latencies),
    }

    report_path = results_dir / "latency_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
