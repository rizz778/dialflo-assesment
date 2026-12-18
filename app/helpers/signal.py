"""Pure waveform windowing and confidence calibration helpers."""
from __future__ import annotations

import numpy as np

from app.core.settings import (
    DEGRADED_CONFIDENCE_CAP,
    DEGRADED_CONFIDENCE_SCALE,
    MAX_INFER_SECONDS,
    SOFTMAX_TEMPERATURE,
    UNKNOWN_THRESHOLD,
    WINDOW_HOP_SECONDS,
)


def select_active_window(
    wave: np.ndarray,
    sr: int,
    max_seconds: float = MAX_INFER_SECONDS,
    hop_seconds: float = WINDOW_HOP_SECONDS,
) -> np.ndarray:
    """Return `wave` if <= `max_seconds`, else the highest-energy contiguous window."""
    wave = np.asarray(wave, dtype=np.float32)
    max_samples = int(round(max_seconds * sr))
    if sr <= 0 or max_samples <= 0 or wave.size <= max_samples:
        return np.ascontiguousarray(wave, dtype=np.float32)

    hop = max(1, int(round(hop_seconds * sr)))
    best_start = 0
    best_energy = -1.0

    # Prefix sum of squares computes exact window energy in O(N) without inner-loop slicing.
    sq = np.square(wave, dtype=np.float64)
    csum = np.empty(sq.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    for start in range(0, wave.size - max_samples + 1, hop):
        energy = csum[start + max_samples] - csum[start]
        if energy > best_energy:
            best_energy = energy
            best_start = start

    return np.ascontiguousarray(wave[best_start : best_start + max_samples], dtype=np.float32)


def calibrated_softmax(logits: np.ndarray, temperature: float = SOFTMAX_TEMPERATURE) -> np.ndarray:
    """Compute temperature-scaled softmax probabilities."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def apply_quality_calibration(
    raw_label: str,
    raw_confidence: float,
    quality: str,
    unknown_threshold: float = UNKNOWN_THRESHOLD,
) -> tuple[str, float]:
    """Adjust confidence for audio quality and abstain to 'unknown' when uncertain."""
    if quality == "insufficient":
        return "unknown", 0.0

    conf = float(np.clip(raw_confidence, 0.0, 1.0))
    if quality == "degraded":
        conf = min(DEGRADED_CONFIDENCE_CAP, conf * DEGRADED_CONFIDENCE_SCALE)

    conf = round(conf, 4)
    if conf < unknown_threshold:
        return "unknown", conf
    return raw_label, conf
