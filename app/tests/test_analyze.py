"""Integration tests for GET /healthz and POST /analyze."""
from __future__ import annotations

import os
import time
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.apis.analyze as analyze_module
from app.helpers.decoder import TARGET_SR
from app.main import app
from app.tests.test_audio import (
    _encode_wav_bytes,
    _encode_with_ffmpeg,
    _make_speech_like_wave,
)

client = TestClient(app)


def _assert_response_contract(body: dict) -> None:
    expected_keys = {
        "contact_id",
        "gender",
        "age_bracket",
        "language",
        "processing_ms",
        "audio_quality",
    }
    assert expected_keys <= body.keys()
    # contact_id must be a valid UUID string
    uuid.UUID(body["contact_id"])
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    assert isinstance(body["processing_ms"], int)
    assert body["processing_ms"] >= 0

    for attr_key in ("gender", "age_bracket", "language"):
        attr = body[attr_key]
        assert {"prediction", "confidence"} <= attr.keys()
        assert 0.0 <= attr["confidence"] <= 1.0

    assert body["gender"]["prediction"] in {"male", "female", "unknown"}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert isinstance(body["language"]["prediction"], str) and len(body["language"]["prediction"]) >= 2


def test_healthz():
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json() == {"ok": True}


def test_ui_index_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert 'fetch("/analyze"' in res.text
    assert 'id="audioFile"' in res.text
    assert "/ws/analyze" in res.text
    assert "AudioWorkletNode" in res.text
    assert "createScriptProcessor" in res.text


def test_analyze_valid_wav_and_5s_latency():
    wave = _make_speech_like_wave(duration_s=5.0, f0=125.0)
    wav_bytes = _encode_wav_bytes(wave, sr=TARGET_SR)

    t0 = time.perf_counter()
    res = client.post("/analyze", files={"audio": ("valid.wav", wav_bytes, "audio/wav")})
    wall_ms = (time.perf_counter() - t0) * 1000.0

    assert res.status_code == 200
    body = res.json()
    _assert_response_contract(body)
    assert body["audio_quality"] == "good"
    assert body["gender"]["prediction"] in {"male", "female"}
    assert body["gender"]["confidence"] >= 0.65
    assert body["processing_ms"] < 500
    assert wall_ms < 500.0


def test_analyze_valid_compressed_webm_opus():
    wave = _make_speech_like_wave(duration_s=2.5, f0=210.0)
    wav_bytes = _encode_wav_bytes(wave, sr=48000)
    webm_bytes = _encode_with_ffmpeg(wav_bytes, fmt="webm", codec="libopus")

    res = client.post("/analyze", files={"audio": ("mic.webm", webm_bytes, "audio/webm")})
    assert res.status_code == 200
    body = res.json()
    _assert_response_contract(body)
    assert body["audio_quality"] in {"good", "degraded"}


def test_analyze_optional_sample_file_if_present():
    sample_path = "samples/sample.wav"
    if not os.path.exists(sample_path):
        pytest.skip("samples/sample.wav not provided locally")
    with open(sample_path, "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    _assert_response_contract(res.json())


def test_analyze_noisy_audio_degrades_or_abstains():
    rng = np.random.default_rng(7)
    clean = _make_speech_like_wave(duration_s=3.0, amplitude=0.25)

    # Moderate background noise -> degraded quality and attenuated confidence
    noisy_mod = clean + rng.normal(0.0, 0.045, size=clean.shape).astype(np.float32)
    res_mod = client.post(
        "/analyze",
        files={"audio": ("noisy_mod.wav", _encode_wav_bytes(noisy_mod), "audio/wav")},
    )
    assert res_mod.status_code == 200
    body_mod = res_mod.json()
    _assert_response_contract(body_mod)
    assert body_mod["audio_quality"] == "degraded"
    assert body_mod["gender"]["confidence"] <= 0.88

    # Pure white noise -> insufficient quality and unknown prediction
    pure_noise = rng.normal(0.0, 0.1, size=TARGET_SR * 3).astype(np.float32)
    res_noise = client.post(
        "/analyze",
        files={"audio": ("white_noise.wav", _encode_wav_bytes(pure_noise), "audio/wav")},
    )
    assert res_noise.status_code == 200
    body_noise = res_noise.json()
    _assert_response_contract(body_noise)
    assert body_noise["audio_quality"] == "insufficient"
    assert body_noise["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body_noise["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_silent_and_short_audio_return_unknown():
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    res_sil = client.post(
        "/analyze",
        files={"audio": ("silence.wav", _encode_wav_bytes(silence), "audio/wav")},
    )
    assert res_sil.status_code == 200
    body_sil = res_sil.json()
    _assert_response_contract(body_sil)
    assert body_sil["audio_quality"] == "insufficient"
    assert body_sil["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body_sil["language"] == {"prediction": "unknown", "confidence": 0.0}

    too_short = _make_speech_like_wave(duration_s=0.25, pauses=False)
    res_short = client.post(
        "/analyze",
        files={"audio": ("short.wav", _encode_wav_bytes(too_short), "audio/wav")},
    )
    assert res_short.status_code == 200
    body_short = res_short.json()
    _assert_response_contract(body_short)
    assert body_short["audio_quality"] == "insufficient"
    assert body_short["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body_short["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_corrupt_and_empty_inputs_fail_gracefully():
    for fname, payload in [
        ("empty.wav", b""),
        ("corrupt.wav", b"RIFF_not_a_valid_audio_stream_0123456789"),
    ]:
        res = client.post("/analyze", files={"audio": (fname, payload, "audio/wav")})
        assert res.status_code == 200
        body = res.json()
        _assert_response_contract(body)
        assert body["audio_quality"] == "insufficient"
        assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
        assert body["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_oversized_upload_returns_413(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(analyze_module, "MAX_UPLOAD_BYTES", 1024)
    payload = b"0" * 2048
    res = client.post("/analyze", files={"audio": ("too_big.wav", payload, "audio/wav")})
    assert res.status_code == 413
    assert "exceeds maximum allowed size" in res.json()["detail"]
