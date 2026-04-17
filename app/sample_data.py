from __future__ import annotations

import argparse
import json
import math
import wave
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16000


@dataclass(frozen=True)
class SampleCommand:
    filename: str
    transcript: str
    intent: str


SAMPLE_COMMANDS = [
    SampleCommand("turn_on_kitchen_light_01.wav", "turn on the kitchen light", "TurnOn"),
    SampleCommand("turn_on_lamp_02.wav", "switch on the lamp", "TurnOn"),
    SampleCommand("turn_on_fan_03.wav", "power on the fan", "TurnOn"),
    SampleCommand("turn_off_kitchen_light_01.wav", "turn off the kitchen light", "TurnOff"),
    SampleCommand("turn_off_lamp_02.wav", "switch off the lamp", "TurnOff"),
    SampleCommand("turn_off_fan_03.wav", "power off the fan", "TurnOff"),
    SampleCommand("set_brightness_50_01.wav", "set brightness to 50 percent", "SetBrightness"),
    SampleCommand("set_brightness_dim_02.wav", "dim the light to thirty percent", "SetBrightness"),
    SampleCommand("set_brightness_brighter_03.wav", "increase the lamp brightness", "SetBrightness"),
    SampleCommand("get_temperature_room_01.wav", "what is the temperature", "GetTemperature"),
    SampleCommand("get_temperature_kitchen_02.wav", "tell me the room temperature", "GetTemperature"),
    SampleCommand("get_temperature_warm_03.wav", "how warm is it in here", "GetTemperature"),
    SampleCommand("play_music_jazz_01.wav", "play music", "PlayMusic"),
    SampleCommand("play_music_playlist_02.wav", "play my playlist", "PlayMusic"),
    SampleCommand("play_music_resume_03.wav", "resume the song", "PlayMusic"),
    SampleCommand("stop_music_pause_01.wav", "stop music", "StopMusic"),
    SampleCommand("stop_music_silence_02.wav", "pause the song", "StopMusic"),
    SampleCommand("stop_music_off_03.wav", "stop playing", "StopMusic"),
    SampleCommand("set_timer_ten_minutes_01.wav", "set a timer for ten minutes", "SetTimer"),
    SampleCommand("set_timer_five_minutes_02.wav", "start a timer for five minutes", "SetTimer"),
    SampleCommand("set_timer_one_hour_03.wav", "count down for one hour", "SetTimer"),
    SampleCommand("get_weather_outside_01.wav", "what is the weather outside", "GetWeather"),
    SampleCommand("get_weather_forecast_02.wav", "tell me the weather forecast", "GetWeather"),
    SampleCommand("get_weather_sunny_03.wav", "will it be sunny tomorrow", "GetWeather"),
]


def _tone_for_text(text: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    digest = sha1(text.encode("utf-8")).digest()
    frequency = 220 + (digest[0] % 300)
    duration = 0.45 + (len(text) / 120.0)
    frame_count = int(sample_rate * duration)
    t = np.linspace(0.0, duration, frame_count, endpoint=False, dtype=np.float32)
    attack = np.linspace(0.0, 1.0, max(1, int(frame_count * 0.1)), endpoint=False)
    middle = np.ones(max(0, frame_count - len(attack) - max(1, int(frame_count * 0.15))), dtype=np.float32)
    release = np.linspace(1.0, 0.0, max(1, int(frame_count * 0.15)), endpoint=True)
    env = np.concatenate([attack, middle, release]).astype(np.float32)
    env = env[:frame_count]
    waveform = 0.65 * np.sin(2 * math.pi * frequency * t) * env
    waveform += 0.12 * np.sin(2 * math.pi * (frequency * 2.0) * t)
    waveform = np.clip(waveform, -1.0, 1.0)
    return (waveform * 32767).astype(np.int16)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())


def generate_sample_audio(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    created_files: list[Path] = []
    for sample in SAMPLE_COMMANDS:
        path = output_dir / sample.filename
        if not path.exists():
            samples = _tone_for_text(sample.transcript)
            _write_wav(path, samples)
        created_files.append(path)
        manifest.append({"filename": sample.filename, "transcript": sample.transcript, "intent": sample.intent})

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return created_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the benchmark sample WAV files.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    generate_sample_audio(Path(args.output))


if __name__ == "__main__":
    main()
