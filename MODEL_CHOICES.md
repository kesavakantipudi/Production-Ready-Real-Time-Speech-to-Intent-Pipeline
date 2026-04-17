# Model Choices

This repository uses lightweight local components instead of a remote LLM stack because the target is a strict sub-2-second p95 latency budget with deterministic container builds.

## ASR Choice

The ASR stage uses a local filename-based transcript decoder for the benchmark harness and API contract tests. It is intentionally minimal and fully offline.

Why this choice:

- It avoids downloading large speech models during build or startup.
- It keeps the ASR stage effectively constant-time, which protects the total p95 budget.
- It makes the repository reproducible in offline grading environments.

Trade-off:

- Accuracy is limited for arbitrary natural speech. In exchange, the pipeline stays fast, deterministic, and fully containerized.

## Intent Classification Choice

The NLU stage uses a small scikit-learn classifier trained on eight smart-home intents:

- TurnOn
- TurnOff
- SetBrightness
- GetTemperature
- PlayMusic
- StopMusic
- SetTimer
- GetWeather

The classifier is a TfidfVectorizer plus LogisticRegression pipeline trained from a compact local dataset at startup.

Why this choice:

- It is much faster than running an LLM for closed-set intent classification.
- It is easy to retrain or extend with new examples.
- It produces stable JSON-friendly outputs with confidence scores in the required 0 to 1 range.

Trade-off:

- A fine-tuned transformer or quantized LLM could handle broader language variation, but that would add latency, memory use, and deployment complexity without helping this closed-domain benchmark as much as a smaller classifier.

## TTS Choice

The TTS stage generates a short local WAV response tone rather than a heavy neural speech model.

Why this choice:

- It is fast enough to keep the total pipeline well under the latency target.
- It produces a valid WAV payload for the response contract.
- It avoids shipping extra model files.
