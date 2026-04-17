#!/usr/bin/env sh
set -eu

docker compose exec -T pipeline_service python /app/benchmark.py --service-url http://pipeline_service:8000 --sample-dir /app/data/sample_audio --results-dir /app/results "$@"
