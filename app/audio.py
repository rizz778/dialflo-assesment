"""Audio quality assessment for decoded mono waveforms.

Decoding lives in `app.helpers.decoder` and is re-exported here so callers
like `app.main` can import both `load_audio` and `assess_quality` cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.helpers.decoder import (
    MAX_AUDIO_SECONDS,
    TARGET_SR,
    AudioDecodeError,
    load_audio,
)

__all__ = [
    "AudioDecodeError",
    "AudioQualityReport",
    "MAX_AUDIO_SECONDS",
    "TARGET_SR",
    "analyze_audio_quality",
    "assess_quality",
    "load_audio",
]


@dataclass(frozen=True)
class AudioQualityReport:
    quality: str  # "good" | "degraded" | "insufficient"
    duration_s: float
    active_speech_s: float
    speech_ratio: float
    rms_dbfs: float
    snr_db: float | None
    clipping_ratio: float
    reason: str


def analyze_audio_quality(wave: np.ndarray, sr: int) -> AudioQualityReport:
    """Assess signal duration, speech activity, SNR, and clipping."""
    if sr <= 0 or wave.size == 0 or not np.all(np.isfinite(wave)):
        return AudioQualityReport(
            quality="insufficient",
            duration_s=0.0,
            active_speech_s=0.0,
            speech_ratio=0.0,
            rms_dbfs=-120.0,
            snr_db=None,
            clipping_ratio=0.0,
            reason="empty_or_invalid_waveform",
        )

    wave = np.asarray(wave, dtype=np.float32)
    duration_s = float(wave.size / sr)
    rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-12)))
    peak = float(np.max(np.abs(wave)))
    clipping_ratio = float(np.mean(np.abs(wave) >= 0.99))

    if duration_s < 0.5:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            reason="too_short",
        )

    if rms < 5e-5 or peak < 2e-4:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            reason="near_silence",
        )

    if clipping_ratio > 0.15:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            reason="severe_clipping",
        )

    # Frame analysis: 20 ms frames with 10 ms hop.
    frame_len = max(64, int(round(0.020 * sr)))
    hop_len = max(32, int(round(0.010 * sr)))
    if wave.size < frame_len:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            reason="too_short",
        )

    frames = np.lib.stride_tricks.sliding_window_view(wave, frame_len)[::hop_len]
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))

    # Spectral analysis per frame for speech-band energy and flatness.
    window = np.hanning(frame_len).astype(np.float32)
    spec = np.fft.rfft(frames * window, axis=1)
    power = np.square(np.abs(spec), dtype=np.float64) + 1e-18
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    speech_band = (freqs >= 80.0) & (freqs <= min(3800.0, 0.48 * sr))
    flatness_band = (freqs >= 120.0) & (freqs <= min(3800.0, 0.48 * sr))

    total_power = np.sum(power, axis=1)
    speech_power = np.sum(power[:, speech_band], axis=1) if np.any(speech_band) else total_power
    voice_band_ratio = speech_power / total_power

    band_power = power[:, flatness_band] if np.any(flatness_band) else power
    geo_mean = np.exp(np.mean(np.log(band_power), axis=1))
    arith_mean = np.mean(band_power, axis=1)
    spectral_flatness = geo_mean / arith_mean

    # Reject stationary pure tones / dial tones (near-constant energy + single-bin spike).
    mean_power_spectrum = np.mean(power, axis=0)
    top2_power_ratio = float(
        np.sum(np.sort(mean_power_spectrum)[-2:]) / max(float(np.sum(mean_power_spectrum)), 1e-18)
    )
    frame_db_std = float(np.std(frame_db))
    if frame_db_std < 1.0 and top2_power_ratio > 0.85:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=0.0,
            speech_ratio=0.0,
            rms_dbfs=rms_dbfs,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            reason="stationary_tone",
        )

    p90_rms = float(np.percentile(frame_rms, 90))
    energy_gate = max(5e-5, 0.15 * p90_rms)
    active_mask = (
        (frame_rms > energy_gate)
        & (spectral_flatness < 0.45)
        & (voice_band_ratio > 0.45)
    )

    hop_s = hop_len / sr
    active_count = int(np.sum(active_mask))
    active_speech_s = float(active_count * hop_s)
    speech_ratio = float(active_count / len(frames))

    if active_speech_s < 0.45:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=active_speech_s,
            speech_ratio=speech_ratio,
            rms_dbfs=rms_dbfs,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            reason="insufficient_speech_activity",
        )

    # Estimate SNR when quiet/noise frames are present.
    quiet_mask = ~active_mask
    snr_db: float | None = None
    if np.sum(quiet_mask) >= max(3, int(0.10 * len(frames))):
        noise_rms = float(np.median(frame_rms[quiet_mask]))
        speech_rms = float(np.median(frame_rms[active_mask]))
        snr_db = float(20.0 * np.log10(max(speech_rms, 1e-12) / max(noise_rms, 1e-12)))

    median_active_flatness = float(np.median(spectral_flatness[active_mask]))

    if snr_db is not None and snr_db < 3.0:
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            active_speech_s=active_speech_s,
            speech_ratio=speech_ratio,
            rms_dbfs=rms_dbfs,
            snr_db=snr_db,
            clipping_ratio=clipping_ratio,
            reason="severe_noise",
        )

    degraded_reasons: list[str] = []
    if duration_s < 1.5 or active_speech_s < 1.2:
        degraded_reasons.append("short_speech")
    if clipping_ratio > 0.02:
        degraded_reasons.append("moderate_clipping")
    if rms_dbfs < -68.0 or (rms_dbfs < -45.0 and (snr_db is None or snr_db < 20.0)):
        degraded_reasons.append("low_volume")
    if snr_db is not None and snr_db < 12.0:
        degraded_reasons.append("background_noise")
    if median_active_flatness > 0.30:
        degraded_reasons.append("noisy_spectrum")

    if degraded_reasons:
        return AudioQualityReport(
            quality="degraded",
            duration_s=duration_s,
            active_speech_s=active_speech_s,
            speech_ratio=speech_ratio,
            rms_dbfs=rms_dbfs,
            snr_db=snr_db,
            clipping_ratio=clipping_ratio,
            reason=",".join(degraded_reasons),
        )

    return AudioQualityReport(
        quality="good",
        duration_s=duration_s,
        active_speech_s=active_speech_s,
        speech_ratio=speech_ratio,
        rms_dbfs=rms_dbfs,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        reason="clean_speech",
    )


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient'."""
    return analyze_audio_quality(wave, sr).quality
