"""Audio quality assessment for decoded mono waveforms.

Decoding lives in `app.helpers.decoder` and is re-exported here so service
callers can import both `load_audio` and `assess_quality` cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.core.settings import (
    ACTIVE_ENERGY_FLOOR,
    ACTIVE_ENERGY_P90_RATIO,
    ACTIVE_FLATNESS_MAX,
    ACTIVE_VOICE_BAND_RATIO_MIN,
    CLIPPING_LEVEL,
    DEGRADED_ACTIVE_SPEECH_SECONDS,
    DEGRADED_DURATION_SECONDS,
    DEGRADED_FLATNESS_MAX,
    DEGRADED_SNR_DB,
    FLATNESS_BAND_LOW_HZ,
    FRAME_HOP_SECONDS,
    FRAME_WINDOW_SECONDS,
    LOW_VOLUME_CLEAN_SNR_DB,
    LOW_VOLUME_HARD_DBFS,
    LOW_VOLUME_SOFT_DBFS,
    MAX_AUDIO_SECONDS,
    MIN_ACTIVE_SPEECH_SECONDS,
    MIN_DURATION_SECONDS,
    MODERATE_CLIPPING_RATIO,
    SEVERE_CLIPPING_RATIO,
    SEVERE_SNR_DB,
    SILENCE_PEAK_THRESHOLD,
    SILENCE_RMS_THRESHOLD,
    SPEECH_BAND_HIGH_HZ,
    SPEECH_BAND_LOW_HZ,
    TARGET_SR,
    TONE_DB_STD_MAX,
    TONE_TOP_BINS,
    TONE_TOP_POWER_RATIO_MIN,
)
from app.helpers.decoder import AudioDecodeError, load_audio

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
    clipping_ratio = float(np.mean(np.abs(wave) >= CLIPPING_LEVEL))

    if duration_s < MIN_DURATION_SECONDS:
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

    if rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD:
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

    if clipping_ratio > SEVERE_CLIPPING_RATIO:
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
    frame_len = max(64, int(round(FRAME_WINDOW_SECONDS * sr)))
    hop_len = max(32, int(round(FRAME_HOP_SECONDS * sr)))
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

    band_hi = min(SPEECH_BAND_HIGH_HZ, 0.48 * sr)
    speech_band = (freqs >= SPEECH_BAND_LOW_HZ) & (freqs <= band_hi)
    flatness_band = (freqs >= FLATNESS_BAND_LOW_HZ) & (freqs <= band_hi)

    total_power = np.sum(power, axis=1)
    speech_power = np.sum(power[:, speech_band], axis=1) if np.any(speech_band) else total_power
    voice_band_ratio = speech_power / total_power

    band_power = power[:, flatness_band] if np.any(flatness_band) else power
    geo_mean = np.exp(np.mean(np.log(band_power), axis=1))
    arith_mean = np.mean(band_power, axis=1)
    spectral_flatness = geo_mean / arith_mean

    # Reject stationary pure tones / dial tones (near-constant energy + few narrowband bins).
    mean_power_spectrum = np.mean(power, axis=0)
    top_bins_power_ratio = float(
        np.sum(np.sort(mean_power_spectrum)[-TONE_TOP_BINS:])
        / max(float(np.sum(mean_power_spectrum)), 1e-18)
    )
    frame_db_std = float(np.std(frame_db))
    if frame_db_std < TONE_DB_STD_MAX and top_bins_power_ratio > TONE_TOP_POWER_RATIO_MIN:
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
    energy_gate = max(ACTIVE_ENERGY_FLOOR, ACTIVE_ENERGY_P90_RATIO * p90_rms)
    active_mask = (
        (frame_rms > energy_gate)
        & (spectral_flatness < ACTIVE_FLATNESS_MAX)
        & (voice_band_ratio > ACTIVE_VOICE_BAND_RATIO_MIN)
    )

    hop_s = hop_len / sr
    active_count = int(np.sum(active_mask))
    active_speech_s = float(active_count * hop_s)
    speech_ratio = float(active_count / len(frames))

    if active_speech_s < MIN_ACTIVE_SPEECH_SECONDS:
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

    if snr_db is not None and snr_db < SEVERE_SNR_DB:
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
    if duration_s < DEGRADED_DURATION_SECONDS or active_speech_s < DEGRADED_ACTIVE_SPEECH_SECONDS:
        degraded_reasons.append("short_speech")
    if clipping_ratio > MODERATE_CLIPPING_RATIO:
        degraded_reasons.append("moderate_clipping")
    if rms_dbfs < LOW_VOLUME_HARD_DBFS or (
        rms_dbfs < LOW_VOLUME_SOFT_DBFS and (snr_db is None or snr_db < LOW_VOLUME_CLEAN_SNR_DB)
    ):
        degraded_reasons.append("low_volume")
    if snr_db is not None and snr_db < DEGRADED_SNR_DB:
        degraded_reasons.append("background_noise")
    if median_active_flatness > DEGRADED_FLATNESS_MAX:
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
