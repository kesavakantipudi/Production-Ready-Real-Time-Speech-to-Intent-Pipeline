from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


ALLOWED_INTENTS = [
    "TurnOn",
    "TurnOff",
    "SetBrightness",
    "GetTemperature",
    "PlayMusic",
    "StopMusic",
    "SetTimer",
    "GetWeather",
]


TRAINING_DATA = {
    "TurnOn": [
        "turn on the kitchen light",
        "switch on the lamp",
        "power on the fan",
        "turn on the living room lights",
    ],
    "TurnOff": [
        "turn off the kitchen light",
        "switch off the lamp",
        "power off the fan",
        "turn off the living room lights",
    ],
    "SetBrightness": [
        "set brightness to 50 percent",
        "dim the light to thirty percent",
        "make the room brighter",
        "increase the lamp brightness",
    ],
    "GetTemperature": [
        "what is the temperature",
        "tell me the room temperature",
        "how warm is it in here",
        "what temperature is the kitchen",
    ],
    "PlayMusic": [
        "play music",
        "start playing jazz",
        "resume the song",
        "play my playlist",
    ],
    "StopMusic": [
        "stop music",
        "pause the song",
        "stop playing",
        "silence the speakers",
    ],
    "SetTimer": [
        "set a timer for ten minutes",
        "start a timer for five minutes",
        "count down for one hour",
        "remind me in fifteen minutes",
    ],
    "GetWeather": [
        "what is the weather outside",
        "tell me the weather forecast",
        "is it raining today",
        "will it be sunny tomorrow",
    ],
}


def _training_corpus() -> tuple[list[str], list[str]]:
    samples: list[str] = []
    labels: list[str] = []
    for intent, phrases in TRAINING_DATA.items():
        for phrase in phrases:
            samples.append(phrase)
            labels.append(intent)
    return samples, labels


@lru_cache(maxsize=1)
def get_intent_classifier() -> Pipeline:
    samples, labels = _training_corpus()
    classifier = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    classifier.fit(samples, labels)
    return classifier


def predict_intent(text: str) -> tuple[str, float]:
    normalized = text.strip().lower()
    if not normalized:
        return "TurnOn", 0.25

    classifier = get_intent_classifier()
    probabilities = classifier.predict_proba([normalized])[0]
    best_index = int(np.argmax(probabilities))
    intent = str(classifier.classes_[best_index])
    confidence = float(probabilities[best_index])
    if intent not in ALLOWED_INTENTS:
        intent = "TurnOn"
        confidence = 0.25
    return intent, max(0.0, min(1.0, confidence))
