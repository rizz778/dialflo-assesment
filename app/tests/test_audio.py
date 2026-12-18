"""Unit tests for in-memory audio decoding and quality gating."""
from __future__ import annotations

import io
import subprocess
import time

import numpy as np
import pytest
import soundfile as sf

from app.helpers.decoder import TARGET_SR, AudioDecodeError, find_ffmpeg, load_audio
from app.service.audio import analyze_audio_quality, assess_quality


def _make_speech_like_wave(
    duration_s: float = 3.0,
    sr: int = TARGET_SR,
    f0: float = 140.0,
    amplitude: float = 0.25,
    pauses: bool = True,
) -> np.ndarray:
    """Synthesize a speech-like harmonic + syllable-modulated signal."""
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    # Harmonic glottal stack with slight vibrato/pitch drift
    f0_t = f0 * (1.0 + 0.04 * np.sin(2.0 * np.pi * 2.2 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr
    signal = (
        0.55 * np.sin(phase)
        + 0.35 * np.sin(2.0 * phase)
        + 0.25 * np.sin(3.0 * phase)
        + 0.15 * np.sin(5.0 * phase)
        + 0.08 * np.sin(8.0 * phase)
    )
    # Syllable envelope (~3.5 Hz)
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.5 * t)
    if pauses and duration_s >= 1.5:
        # Insert natural brief pauses (quiet background)
        env[(t > 0.9) & (t < 1.15)] *= 0.02
        env[(t > 2.0) & (t < 2.2)] *= 0.02
    wave = (signal * env).astype(np.float32)
    wave = wave / (np.max(np.abs(wave)) + 1e-8) * amplitude
    # Tiny realistic mic floor
    wave += rng.normal(0.0, amplitude * 0.005, size=wave.shape).astype(np.float32)
    return wave


def _encode_wav_bytes(wave: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _encode_with_ffmpeg(wav_bytes: bytes, fmt: str, codec: str) -> bytes:
    ffmpeg_exe = find_ffmpeg()
    assert ffmpeg_exe is not None, "ffmpeg binary must be available"
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-c:a",
            codec,
            "-f",
            fmt,
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        timeout=10,
        check=True,
    )
    return proc.stdout


def test_load_audio_resamples_stereo_wav_to_16k_mono():
    sr_in = 48000
    mono = _make_speech_like_wave(duration_s=2.0, sr=sr_in)
    stereo = np.column_stack([mono, mono * 0.5])
    wav_bytes = _encode_wav_bytes(stereo, sr=sr_in)

    wave, sr = load_audio(wav_bytes)
    assert sr == TARGET_SR
    assert wave.ndim == 1
    assert wave.dtype == np.float32
    assert abs(len(wave) - 2 * TARGET_SR) <= 32


def test_load_audio_decodes_mp3_and_webm_opus_in_memory():
    wave_in = _make_speech_like_wave(duration_s=2.5, sr=48000)
    wav_bytes = _encode_wav_bytes(wave_in, sr=48000)

    webm_bytes = _encode_with_ffmpeg(wav_bytes, fmt="webm", codec="libopus")
    mp3_bytes = _encode_with_ffmpeg(wav_bytes, fmt="mp3", codec="libmp3lame")

    for payload in (webm_bytes, mp3_bytes):
        wave, sr = load_audio(payload)
        assert sr == TARGET_SR
        assert wave.dtype == np.float32
        assert 2.3 <= len(wave) / sr <= 2.7
        assert assess_quality(wave, sr) in {"good", "degraded"}


def test_load_audio_rejects_empty_and_corrupt_bytes():
    with pytest.raises(AudioDecodeError):
        load_audio(b"")
    with pytest.raises(AudioDecodeError):
        load_audio(b"not-a-valid-audio-stream-1234567890")


def test_assess_quality_flags_clean_speech_good():
    wave = _make_speech_like_wave(duration_s=3.0, pauses=True)
    report = analyze_audio_quality(wave, TARGET_SR)
    assert report.quality == "good"
    assert report.active_speech_s >= 1.2

    # Continuous speech without long pauses should also pass as good
    continuous = _make_speech_like_wave(duration_s=3.0, pauses=False)
    assert assess_quality(continuous, TARGET_SR) == "good"


def test_assess_quality_flags_degraded_conditions():
    # Short speech (~0.8s)
    short_speech = _make_speech_like_wave(duration_s=0.8, pauses=False)
    assert assess_quality(short_speech, TARGET_SR) == "degraded"

    # Very faint speech near quantization floor (~ -69 dBFS)
    quiet = _make_speech_like_wave(duration_s=3.0, amplitude=0.0009)
    assert assess_quality(quiet, TARGET_SR) == "degraded"

    # Speech with moderate background noise (SNR ~ 7 dB)
    rng = np.random.default_rng(7)
    clean = _make_speech_like_wave(duration_s=3.0, amplitude=0.25)
    noisy = clean + rng.normal(0.0, 0.045, size=clean.shape).astype(np.float32)
    assert assess_quality(noisy, TARGET_SR) == "degraded"

    # Moderate clipping (~5% samples clipped)
    clipped = np.clip(_make_speech_like_wave(duration_s=3.0, amplitude=1.45), -1.0, 1.0)
    assert assess_quality(clipped, TARGET_SR) == "degraded"


def test_assess_quality_flags_insufficient_conditions():
    rng = np.random.default_rng(123)

    # Too short (< 0.5s)
    too_short = _make_speech_like_wave(duration_s=0.25, pauses=False)
    assert assess_quality(too_short, TARGET_SR) == "insufficient"

    # Near silence
    silence = np.zeros(TARGET_SR * 3, dtype=np.float32)
    assert assess_quality(silence, TARGET_SR) == "insufficient"

    # Pure white noise
    white_noise = rng.normal(0.0, 0.1, size=TARGET_SR * 3).astype(np.float32)
    assert assess_quality(white_noise, TARGET_SR) == "insufficient"

    # Stationary pure tones and dual-tone dial tone
    t = np.linspace(0.0, 3.0, TARGET_SR * 3, endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    assert assess_quality(tone, TARGET_SR) == "insufficient"
    tone_1k = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    assert assess_quality(tone_1k, TARGET_SR) == "insufficient"
    dial_tone = 0.15 * np.sin(2.0 * np.pi * 350.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    assert assess_quality(dial_tone, TARGET_SR) == "insufficient"

    # Severe clipping (> 15% clipped)
    severe_clip = np.clip(_make_speech_like_wave(duration_s=3.0, amplitude=5.0), -1.0, 1.0)
    assert assess_quality(severe_clip, TARGET_SR) == "insufficient"


def test_5s_decode_and_quality_latency_budget():
    wave_in = _make_speech_like_wave(duration_s=5.0, sr=TARGET_SR)
    wav_bytes = _encode_wav_bytes(wave_in, sr=TARGET_SR)

    t0 = time.perf_counter()
    wave, sr = load_audio(wav_bytes)
    quality = assess_quality(wave, sr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert quality == "good"
    assert elapsed_ms < 100.0, f"Decode + quality took {elapsed_ms:.1f} ms"
