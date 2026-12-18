"""Tests for WebSocket streaming (/ws/analyze), bounded buffer, and smoothing."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.apis.ws_analyze as ws_module
from app.core.schemas import Attribute
from app.core.settings import TARGET_SR, WS_MAX_BUFFER_SECONDS
from app.helpers.streaming import BoundedAudioBuffer, QualityWeightedSmoother
from app.main import app
from app.tests.test_audio import _make_speech_like_wave

client = TestClient(app)


def _float_to_pcm16_bytes(wave: np.ndarray) -> bytes:
    clipped = np.clip(wave, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def test_bounded_audio_buffer_caps_at_6s_and_resamples():
    buf = BoundedAudioBuffer(target_sr=TARGET_SR, max_seconds=WS_MAX_BUFFER_SECONDS)
    # Stream 8.0 seconds of 48 kHz stereo audio in 1.0s chunks
    chunk_1s_48k = _make_speech_like_wave(duration_s=1.0, sr=48000, pauses=False)
    stereo = np.column_stack([chunk_1s_48k, chunk_1s_48k * 0.8]).reshape(-1)
    pcm_bytes = _float_to_pcm16_bytes(stereo)

    for _ in range(8):
        buf.append_pcm16(pcm_bytes, sample_rate=48000, channels=2)

    assert buf.duration_seconds <= WS_MAX_BUFFER_SECONDS
    assert buf.total_samples == int(WS_MAX_BUFFER_SECONDS * TARGET_SR)
    wave = buf.get_waveform()
    assert wave.dtype == np.float32
    assert len(wave) == int(WS_MAX_BUFFER_SECONDS * TARGET_SR)

    buf.clear()
    assert buf.total_samples == 0
    assert buf.duration_seconds == 0.0


def test_quality_weighted_smoother_downweights_degraded_and_blocks_short_lang():
    smoother = QualityWeightedSmoother(base_alpha=0.65)
    # Clean observation sets male high confidence
    g1 = smoother.smooth_gender(Attribute(prediction="male", confidence=0.92), quality="good")
    assert g1.prediction == "male"
    assert g1.confidence == 0.92

    # Single noisy degraded flip shouldn't overpower prior clean observation immediately
    g2 = smoother.smooth_gender(Attribute(prediction="female", confidence=0.70), quality="degraded")
    assert g2.prediction == "male"

    # Very short clip must keep language unknown
    l_short = smoother.smooth_language(
        Attribute(prediction="en", confidence=0.95),
        quality="good",
        duration_s=0.7,
        min_seconds=1.2,
    )
    assert l_short == Attribute(prediction="unknown", confidence=0.0)


def test_ws_streaming_progressive_and_short_language_guard():
    speech = _make_speech_like_wave(duration_s=3.0, sr=TARGET_SR, f0=125.0)
    chunk_samples = int(0.5 * TARGET_SR)

    messages = []
    with client.websocket_connect("/ws/analyze") as ws:
        for i in range(6):
            chunk = speech[i * chunk_samples : (i + 1) * chunk_samples]
            ws.send_bytes(_float_to_pcm16_bytes(chunk))
            msg = ws.receive_json()
            messages.append(msg)

    assert len(messages) == 6
    assert all(m["type"] == "prediction" for m in messages)
    # First chunk is 0.5s (< WS_LANGUAGE_MIN_SECONDS): must not hallucinate language
    assert messages[0]["buffered_seconds"] == pytest.approx(0.5, abs=0.02)
    assert messages[0]["language"] == {"prediction": "unknown", "confidence": 0.0}
    # Later chunks accumulate smoothly and stay bounded
    assert messages[-1]["buffered_seconds"] == pytest.approx(3.0, abs=0.02)
    assert messages[-1]["gender"]["prediction"] in {"male", "female", "unknown"}
    assert messages[-1]["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}


def test_ws_config_resampling_flush_and_6s_cap():
    speech_48k = _make_speech_like_wave(duration_s=7.2, sr=48000, f0=190.0)
    step_48k = int(1.2 * 48000)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_json({"type": "config", "sample_rate": 48000, "channels": 1})
        cfg_ack = ws.receive_json()
        assert cfg_ack == {"type": "configured", "sample_rate": 48000, "channels": 1}

        for i in range(6):
            chunk = speech_48k[i * step_48k : (i + 1) * step_48k]
            ws.send_bytes(_float_to_pcm16_bytes(chunk))
            msg = ws.receive_json()
            assert msg["buffered_seconds"] <= WS_MAX_BUFFER_SECONDS

        # Trailing sub-step chunk followed by explicit flush
        tail = speech_48k[: int(0.2 * 48000)]
        ws.send_bytes(_float_to_pcm16_bytes(tail))
        ws.send_json({"type": "flush"})
        final_msg = ws.receive_json()
        assert final_msg["type"] == "prediction"
        assert final_msg["is_final"] is True
        assert final_msg["buffered_seconds"] == pytest.approx(WS_MAX_BUFFER_SECONDS, abs=0.05)


def test_ws_reset_clears_buffer_and_state():
    speech = _make_speech_like_wave(duration_s=1.0, sr=TARGET_SR, f0=130.0)
    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(_float_to_pcm16_bytes(speech))
        pred_msg = ws.receive_json()
        assert pred_msg["buffered_seconds"] == pytest.approx(1.0, abs=0.02)

        ws.send_json({"type": "reset"})
        reset_ack = ws.receive_json()
        assert reset_ack == {"type": "reset", "ok": True, "buffered_seconds": 0.0}

        ws.send_json({"type": "flush"})
        empty_flush = ws.receive_json()
        assert empty_flush["is_final"] is True
        assert empty_flush["buffered_seconds"] == 0.0
        assert empty_flush["audio_quality"] == "insufficient"
        assert empty_flush["gender"] == {"prediction": "unknown", "confidence": 0.0}
        assert empty_flush["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_ws_malformed_chunks_and_recovery(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ws_module, "WS_MAX_CHUNK_BYTES", 64000)

    valid_speech = _make_speech_like_wave(duration_s=1.0, sr=TARGET_SR, f0=140.0)
    with client.websocket_connect("/ws/analyze") as ws:
        # Odd byte count (not valid PCM16)
        ws.send_bytes(b"\x01\x02\x03")
        err1 = ws.receive_json()
        assert err1["type"] == "error"
        assert err1["audio_quality"] == "insufficient"

        # Oversized binary frame
        ws.send_bytes(b"\x00" * 65000)
        err2 = ws.receive_json()
        assert err2["type"] == "error"

        # Invalid JSON text frame
        ws.send_text("{bad-json")
        err3 = ws.receive_json()
        assert err3["type"] == "error"

        # Invalid sample rate config
        ws.send_json({"type": "config", "sample_rate": 123, "channels": 1})
        err4 = ws.receive_json()
        assert err4["type"] == "error"

        # Session recovers cleanly on valid PCM16 audio
        ws.send_bytes(_float_to_pcm16_bytes(valid_speech))
        ok_msg = ws.receive_json()
        assert ok_msg["type"] == "prediction"
        assert ok_msg["buffered_seconds"] == pytest.approx(1.0, abs=0.02)


def test_ws_clears_buffer_on_disconnect(monkeypatch: pytest.MonkeyPatch):
    clear_calls = {"count": 0}
    orig_clear = BoundedAudioBuffer.clear

    def tracked_clear(self: BoundedAudioBuffer) -> None:
        clear_calls["count"] += 1
        orig_clear(self)

    monkeypatch.setattr(BoundedAudioBuffer, "clear", tracked_clear)

    speech = _make_speech_like_wave(duration_s=0.6, sr=TARGET_SR, f0=140.0)
    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(_float_to_pcm16_bytes(speech))
        _ = ws.receive_json()

    assert clear_calls["count"] >= 1
