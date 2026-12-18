"""In-memory audio decoding and resampling helpers.

All decoding happens strictly in memory (BytesIO / stdin-stdout pipes to ffmpeg)
with zero temporary files written to disk so caller audio is never persisted.
"""
from __future__ import annotations

import io
import math
import shutil
import subprocess
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import resample, resample_poly

from app.core.settings import (
    FFMPEG_TIMEOUT_SECONDS,
    MAX_AUDIO_SECONDS,
    MIN_AUDIO_PAYLOAD_BYTES,
    TARGET_SR,
)


class AudioDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid audio waveform."""


@lru_cache(maxsize=1)
def find_ffmpeg() -> str | None:
    """Locate system ffmpeg (cached) or fall back to imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def resample_audio(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a mono waveform from `orig_sr` to `target_sr` as float32."""
    if orig_sr == target_sr or wave.size == 0:
        return wave.astype(np.float32, copy=False)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    if max(up, down) <= 1000:
        resampled = resample_poly(wave, up, down)
    else:
        num_samples = max(1, int(round(len(wave) * (target_sr / orig_sr))))
        resampled = resample(wave, num_samples)
    return np.asarray(resampled, dtype=np.float32)


def _decode_with_soundfile(
    raw: bytes, target_sr: int, max_seconds: float | None
) -> tuple[np.ndarray, int]:
    with sf.SoundFile(io.BytesIO(raw)) as snd:
        sr = int(snd.samplerate)
        if sr <= 0:
            raise AudioDecodeError("Invalid sample rate in audio header")
        frames_to_read = int(sr * max_seconds) if max_seconds is not None else -1
        data = snd.read(frames=frames_to_read, dtype="float32", always_2d=True)
    if data.size == 0:
        raise AudioDecodeError("Decoded audio contains zero samples")
    mono = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1, dtype=np.float32)
    wave = resample_audio(mono, sr, target_sr)
    return np.ascontiguousarray(wave, dtype=np.float32), target_sr


def _detect_ffmpeg_input_format(raw: bytes) -> str | None:
    """Identify common compressed container headers to avoid slow probing."""
    if raw.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if raw.startswith(b"OggS"):
        return "ogg"
    if raw.startswith(b"ID3") or (len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return "mp3"
    return None


def _decode_with_ffmpeg(
    raw: bytes, target_sr: int, max_seconds: float | None
) -> tuple[np.ndarray, int]:
    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        raise AudioDecodeError("Unsupported audio format and ffmpeg is not available")

    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
    ]
    fmt = _detect_ffmpeg_input_format(raw)
    if fmt:
        cmd.extend(["-f", fmt])
    cmd.extend(["-i", "pipe:0", "-vn"])
    if max_seconds is not None:
        cmd.extend(["-t", f"{max_seconds:.3f}"])
    cmd.extend(
        [
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
    )

    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("Audio decoding timed out") from exc
    except OSError as exc:
        raise AudioDecodeError(f"Failed to invoke ffmpeg: {exc}") from exc

    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioDecodeError(f"ffmpeg failed to decode audio: {err or 'empty output'}")

    # Trim any trailing partial float32 sample bytes cleanly.
    valid_bytes = len(proc.stdout) - (len(proc.stdout) % 4)
    if valid_bytes <= 0:
        raise AudioDecodeError("Decoded audio contains zero samples")

    wave = np.frombuffer(proc.stdout[:valid_bytes], dtype=np.float32).copy()
    return np.ascontiguousarray(wave, dtype=np.float32), target_sr


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    max_seconds: float | None = MAX_AUDIO_SECONDS,
) -> tuple[np.ndarray, int]:
    """Decode raw bytes to a mono float32 waveform at `target_sr` in memory.

    Supports WAV/FLAC/OGG via libsndfile and compressed formats (MP3, WebM/Opus,
    M4A/AAC) via an in-memory ffmpeg pipe. Never writes audio bytes to disk.
    """
    if not raw or len(raw) < MIN_AUDIO_PAYLOAD_BYTES:
        raise AudioDecodeError("Empty or truncated audio payload")
    if target_sr <= 0:
        raise ValueError("target_sr must be positive")

    try:
        wave, sr = _decode_with_soundfile(raw, target_sr, max_seconds)
    except AudioDecodeError:
        raise
    except Exception:
        wave, sr = _decode_with_ffmpeg(raw, target_sr, max_seconds)

    if wave.size == 0 or not np.all(np.isfinite(wave)):
        raise AudioDecodeError("Decoded waveform is empty or contains non-finite values")

    return wave, sr
