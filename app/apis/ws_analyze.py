"""WebSocket streaming inference endpoint (/ws/analyze)."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.schemas import Attribute, StreamAnalyzeResponse
from app.core.settings import (
    TARGET_SR,
    WS_LANGUAGE_MIN_SECONDS,
    WS_MAX_BUFFER_SECONDS,
    WS_MAX_CHUNK_BYTES,
    WS_MAX_SAMPLE_RATE,
    WS_MIN_INFER_SECONDS,
    WS_MIN_SAMPLE_RATE,
    WS_STEP_SECONDS,
)
from app.helpers.streaming import BoundedAudioBuffer, QualityWeightedSmoother
from app.service.audio import analyze_audio_quality
from app.service.inference import Predictor

logger = logging.getLogger("dialflo.ws")
router = APIRouter(tags=["streaming"])


def _run_stream_step(
    wave: np.ndarray,
    predictor: Predictor,
    smoother: QualityWeightedSmoother,
) -> tuple[Attribute, Attribute, str, str]:
    """Assess quality and run progressive smoothed inference in a worker thread."""
    if wave.size == 0:
        return (
            Attribute(prediction="unknown", confidence=0.0),
            Attribute(prediction="unknown", confidence=0.0),
            "insufficient",
            "empty_buffer",
        )

    report = analyze_audio_quality(wave, TARGET_SR)
    raw_attrs = predictor.predict(wave, TARGET_SR, quality=report.quality)
    gender = smoother.smooth_gender(raw_attrs["gender"], report.quality)
    language = smoother.smooth_language(
        raw_attrs["language"],
        quality=report.quality,
        duration_s=report.duration_s,
        min_seconds=WS_LANGUAGE_MIN_SECONDS,
    )
    return gender, language, report.quality, report.reason


@router.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket) -> None:
    await websocket.accept()
    contact_id = str(uuid.uuid4())
    predictor: Predictor = websocket.app.state.predictor
    buffer = BoundedAudioBuffer(target_sr=TARGET_SR, max_seconds=WS_MAX_BUFFER_SECONDS)
    smoother = QualityWeightedSmoother()

    client_sr = TARGET_SR
    client_channels = 1
    min_infer_samples = int(round(WS_MIN_INFER_SECONDS * TARGET_SR))
    step_samples = int(round(WS_STEP_SECONDS * TARGET_SR))

    async def _emit_prediction(is_final: bool) -> None:
        t0 = time.perf_counter()
        wave = buffer.get_waveform()
        buffer.mark_evaluated()
        gender, language, quality, reason = await asyncio.to_thread(
            _run_stream_step, wave, predictor, smoother
        )
        processing_ms = int((time.perf_counter() - t0) * 1000)
        resp = StreamAnalyzeResponse(
            type="prediction",
            contact_id=contact_id,
            gender=gender,
            age_bracket=Attribute(),
            language=language,
            processing_ms=processing_ms,
            audio_quality=quality,
            buffered_seconds=buffer.duration_seconds,
            is_final=is_final,
        )
        logger.info(
            "ws_analyze contact_id=%s final=%s buf_s=%.2f quality=%s reason=%s gender=%s(%.4f) lang=%s(%.4f) ms=%d",
            contact_id,
            is_final,
            resp.buffered_seconds,
            quality,
            reason,
            gender.prediction,
            gender.confidence,
            language.prediction,
            language.confidence,
            processing_ms,
        )
        await websocket.send_json(resp.model_dump())

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            raw_bytes = msg.get("bytes")
            raw_text = msg.get("text")

            if raw_bytes is not None:
                if len(raw_bytes) > WS_MAX_CHUNK_BYTES:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "detail": f"Audio chunk exceeds {WS_MAX_CHUNK_BYTES} byte limit.",
                            "audio_quality": "insufficient",
                        }
                    )
                    continue
                try:
                    buffer.append_pcm16(raw_bytes, sample_rate=client_sr, channels=client_channels)
                except ValueError as exc:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "detail": str(exc),
                            "audio_quality": "insufficient",
                        }
                    )
                    continue

                if (
                    buffer.total_samples >= min_infer_samples
                    and buffer.pending_samples >= step_samples
                ):
                    await _emit_prediction(is_final=False)
                continue

            if raw_text is not None:
                try:
                    cmd = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "detail": "Malformed JSON control frame.",
                            "audio_quality": "insufficient",
                        }
                    )
                    continue

                if not isinstance(cmd, dict) or "type" not in cmd:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "detail": "Control frame must be a JSON object with a 'type' field.",
                            "audio_quality": "insufficient",
                        }
                    )
                    continue

                msg_type = cmd.get("type")
                if msg_type == "config":
                    sr = cmd.get("sample_rate", client_sr)
                    ch = cmd.get("channels", client_channels)
                    if (
                        not isinstance(sr, int)
                        or isinstance(sr, bool)
                        or not (WS_MIN_SAMPLE_RATE <= sr <= WS_MAX_SAMPLE_RATE)
                    ):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "detail": f"sample_rate must be an integer between {WS_MIN_SAMPLE_RATE} and {WS_MAX_SAMPLE_RATE}.",
                                "audio_quality": "insufficient",
                            }
                        )
                        continue
                    if not isinstance(ch, int) or isinstance(ch, bool) or ch not in (1, 2):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "detail": "channels must be 1 or 2.",
                                "audio_quality": "insufficient",
                            }
                        )
                        continue
                    client_sr = sr
                    client_channels = ch
                    await websocket.send_json(
                        {
                            "type": "configured",
                            "sample_rate": client_sr,
                            "channels": client_channels,
                        }
                    )
                elif msg_type == "flush":
                    await _emit_prediction(is_final=True)
                elif msg_type == "reset":
                    buffer.clear()
                    smoother.reset()
                    await websocket.send_json({"type": "reset", "ok": True, "buffered_seconds": 0.0})
                elif msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "detail": f"Unsupported control message type: {msg_type}",
                            "audio_quality": "insufficient",
                        }
                    )
    except WebSocketDisconnect:
        pass
    finally:
        # Guarantee zero in-memory retention after client disconnects.
        buffer.clear()
        smoother.reset()
        logger.info("ws_disconnect contact_id=%s buffer_cleared=true", contact_id)
