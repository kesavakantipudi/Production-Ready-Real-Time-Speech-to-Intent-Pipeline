from __future__ import annotations

import hashlib
import io
import math
import wave

import numpy as np


def _envelope(length: int) -> np.ndarray:
    attack = max(1, int(length * 0.08))
    release = max(1, int(length * 0.12))
    sustain = max(0, length - attack - release)
    attack_curve = np.linspace(0.0, 1.0, attack, endpoint=False)
    sustain_curve = np.ones(sustain, dtype=np.float32)
    release_curve = np.linspace(1.0, 0.0, release, endpoint=True)
    return np.concatenate([attack_curve, sustain_curve, release_curve]).astype(np.float32)


def synthesize_response_audio(text: str, sample_rate: int = 16000) -> bytes:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    base_frequency = 180 + (digest[0] % 180)
    length_seconds = 0.45 + min(len(text) / 80.0, 0.65)
    frame_count = int(sample_rate * length_seconds)
    t = np.linspace(0.0, length_seconds, frame_count, endpoint=False, dtype=np.float32)
    waveform = (
        0.50 * np.sin(2 * math.pi * base_frequency * t)
        + 0.25 * np.sin(2 * math.pi * (base_frequency * 2.0) * t)
        + 0.15 * np.sin(2 * math.pi * (base_frequency * 3.0) * t)
    ).astype(np.float32)
    waveform *= _envelope(frame_count)
    waveform *= 0.6
    pcm = np.clip(waveform, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()
