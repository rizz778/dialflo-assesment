"""Bounded in-memory streaming audio buffer and quality-weighted smoothing."""
from __future__ import annotations

from collections import deque

import numpy as np

from app.core.schemas import Attribute
from app.core.settings import (
    LANGUAGE_UNKNOWN_THRESHOLD,
    TARGET_SR,
    UNKNOWN_THRESHOLD,
    WS_EMA_BASE_ALPHA,
    WS_MAX_BUFFER_SECONDS,
    WS_QUALITY_WEIGHTS,
)
from app.helpers.decoder import resample_audio


class BoundedAudioBuffer:
    """Thread-safe / single-session sliding audio buffer capped at `max_seconds`."""

    def __init__(
        self,
        target_sr: int = TARGET_SR,
        max_seconds: float = WS_MAX_BUFFER_SECONDS,
    ) -> None:
        self.target_sr = target_sr
        self.max_samples = int(round(max_seconds * target_sr))
        self._chunks: deque[np.ndarray] = deque()
        self._total_samples = 0
        self._pending_samples = 0

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def pending_samples(self) -> int:
        return self._pending_samples

    @property
    def duration_seconds(self) -> float:
        return round(self._total_samples / self.target_sr, 3)

    def append_pcm16(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> int:
        """Decode PCM16 bytes, downmix/resample to 16 kHz mono, and enforce 6s cap."""
        frame_bytes = 2 * channels
        if not pcm_bytes or (len(pcm_bytes) % frame_bytes) != 0:
            raise ValueError(
                f"PCM16 byte length ({len(pcm_bytes)}) must be a positive multiple of {frame_bytes}."
            )

        pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)

        wave = resample_audio(pcm, sample_rate, self.target_sr)
        if wave.size == 0:
            return 0

        if wave.size >= self.max_samples:
            # New chunk alone exceeds the max window: keep only its trailing 6s.
            self._chunks.clear()
            tail = np.ascontiguousarray(wave[-self.max_samples :], dtype=np.float32)
            self._chunks.append(tail)
            self._total_samples = tail.size
            self._pending_samples += tail.size
            return int(tail.size)

        self._chunks.append(np.ascontiguousarray(wave, dtype=np.float32))
        self._total_samples += wave.size
        self._pending_samples += wave.size

        # Trim oldest samples from head while staying strictly <= max_samples.
        while self._total_samples > self.max_samples and self._chunks:
            excess = self._total_samples - self.max_samples
            head = self._chunks[0]
            if head.size <= excess:
                self._chunks.popleft()
                self._total_samples -= head.size
            else:
                self._chunks[0] = np.ascontiguousarray(head[excess:], dtype=np.float32)
                self._total_samples -= excess

        return int(wave.size)

    def get_waveform(self) -> np.ndarray:
        """Return contiguous 16 kHz mono float32 copy of the buffered window."""
        if not self._chunks:
            return np.empty(0, dtype=np.float32)
        if len(self._chunks) == 1:
            return self._chunks[0].copy()
        return np.concatenate(list(self._chunks))

    def mark_evaluated(self) -> None:
        self._pending_samples = 0

    def clear(self) -> None:
        self._chunks.clear()
        self._total_samples = 0
        self._pending_samples = 0


class QualityWeightedSmoother:
    """Quality-weighted exponential moving average over progressive predictions."""

    def __init__(self, base_alpha: float = WS_EMA_BASE_ALPHA) -> None:
        self.base_alpha = base_alpha
        self._gender_probs: dict[str, float] | None = None
        self._lang_probs: dict[str, float] | None = None

    def reset(self) -> None:
        self._gender_probs = None
        self._lang_probs = None

    def _effective_alpha(self, quality: str) -> float:
        weight = WS_QUALITY_WEIGHTS.get(quality, 0.0)
        return float(np.clip(self.base_alpha * weight, 0.0, 1.0))

    @staticmethod
    def _to_binary_distribution(attr: Attribute) -> dict[str, float] | None:
        if attr.prediction not in {"male", "female"} or attr.confidence <= 0.0:
            return None
        other = "female" if attr.prediction == "male" else "male"
        p = float(np.clip(attr.confidence, 0.5, 1.0))
        return {attr.prediction: p, other: 1.0 - p}

    def smooth_gender(self, raw_attr: Attribute, quality: str) -> Attribute:
        if quality == "insufficient":
            if self._gender_probs is None:
                return Attribute(prediction="unknown", confidence=0.0)
            return Attribute(prediction="unknown", confidence=0.0)

        obs = self._to_binary_distribution(raw_attr)
        alpha = self._effective_alpha(quality)

        if obs is None or alpha <= 0.0:
            if self._gender_probs is None:
                return Attribute(prediction="unknown", confidence=0.0)
            best_lbl = max(self._gender_probs, key=self._gender_probs.__getitem__)
            best_conf = round(float(self._gender_probs[best_lbl]), 4)
            if best_conf < UNKNOWN_THRESHOLD:
                return Attribute(prediction="unknown", confidence=best_conf)
            return Attribute(prediction=best_lbl, confidence=best_conf)

        if self._gender_probs is None:
            self._gender_probs = dict(obs)
        else:
            for k in ("male", "female"):
                self._gender_probs[k] = (1.0 - alpha) * self._gender_probs[k] + alpha * obs[k]

        best_lbl = max(self._gender_probs, key=self._gender_probs.__getitem__)
        best_conf = round(float(self._gender_probs[best_lbl]), 4)
        if best_conf < UNKNOWN_THRESHOLD:
            return Attribute(prediction="unknown", confidence=best_conf)
        return Attribute(prediction=best_lbl, confidence=best_conf)

    def smooth_language(
        self,
        raw_attr: Attribute,
        quality: str,
        duration_s: float,
        min_seconds: float,
    ) -> Attribute:
        if quality == "insufficient" or duration_s < min_seconds:
            return Attribute(prediction="unknown", confidence=0.0)

        alpha = self._effective_alpha(quality)
        if raw_attr.prediction == "unknown" or raw_attr.confidence <= 0.0 or alpha <= 0.0:
            if not self._lang_probs:
                return Attribute(prediction="unknown", confidence=0.0)
            best_lbl = max(self._lang_probs, key=self._lang_probs.__getitem__)
            best_conf = round(float(self._lang_probs[best_lbl]), 4)
            if best_conf < LANGUAGE_UNKNOWN_THRESHOLD:
                return Attribute(prediction="unknown", confidence=best_conf)
            return Attribute(prediction=best_lbl, confidence=best_conf)

        obs_lbl = raw_attr.prediction
        obs_conf = float(np.clip(raw_attr.confidence, 0.0, 1.0))

        if self._lang_probs is None:
            self._lang_probs = {obs_lbl: obs_conf}
        else:
            # Decay existing tracked languages and accumulate observed language score.
            for lbl in list(self._lang_probs.keys()):
                self._lang_probs[lbl] *= 1.0 - alpha
            self._lang_probs[obs_lbl] = self._lang_probs.get(obs_lbl, 0.0) + alpha * obs_conf
            # Normalize tracked top probabilities while preserving remaining mass for unseen classes.
            total = sum(self._lang_probs.values())
            if total > 1.0:
                for lbl in self._lang_probs:
                    self._lang_probs[lbl] /= total

        best_lbl = max(self._lang_probs, key=self._lang_probs.__getitem__)
        best_conf = round(float(np.clip(self._lang_probs[best_lbl], 0.0, 1.0)), 4)
        if best_conf < LANGUAGE_UNKNOWN_THRESHOLD:
            return Attribute(prediction="unknown", confidence=best_conf)
        return Attribute(prediction=best_lbl, confidence=best_conf)
