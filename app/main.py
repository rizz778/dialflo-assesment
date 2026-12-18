"""POST /analyze — take caller audio, return estimated attributes.

Privacy: uploaded audio bytes are read into memory with an upper size bound,
decoded strictly in memory (`BytesIO` / `ffmpeg` stdin-stdout pipes), and never
written to application storage or logged.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.audio import AudioDecodeError, analyze_audio_quality
from app.core.config import (
    APP_TITLE,
    LOG_LEVEL,
    MAX_UPLOAD_BYTES,
    UPLOAD_READ_CHUNK_BYTES,
)
from app.helpers.decoder import load_audio
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute

logger = logging.getLogger("dialflo.api")
if not logger.handlers:
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

app = FastAPI(title=APP_TITLE)
predictor = Predictor()


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload into memory without exceeding `max_bytes`."""
    if upload.size is not None and upload.size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Audio upload exceeds maximum allowed size of {max_bytes} bytes.",
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Audio upload exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _analyze_bytes(raw: bytes) -> tuple[dict[str, Attribute], str, str]:
    """Decode audio, assess quality, and run inference in a worker thread."""
    wave, sr = load_audio(raw)
    report = analyze_audio_quality(wave, sr)
    attrs = predictor.predict(wave, sr, quality=report.quality)
    return attrs, report.quality, report.reason


@app.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(audio: UploadFile = File(...)) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    raw = b""
    payload_bytes = 0
    quality = "insufficient"
    quality_reason = "unprocessed"
    attrs: dict[str, Attribute] = {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }

    try:
        raw = await _read_bounded_upload(audio, MAX_UPLOAD_BYTES)
        payload_bytes = len(raw)

        try:
            attrs, quality, quality_reason = await asyncio.to_thread(_analyze_bytes, raw)
        except AudioDecodeError as exc:
            quality = "insufficient"
            quality_reason = f"decode_error:{type(exc).__name__}"
        except Exception:
            logger.exception("Unexpected inference failure contact_id=%s", contact_id)
            quality = "insufficient"
            quality_reason = "processing_error"
    finally:
        # Release upload handle/buffer immediately; zero audio persistence.
        raw = b""
        await audio.close()

    processing_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "analyze contact_id=%s bytes=%d quality=%s reason=%s gender=%s conf=%.4f ms=%d",
        contact_id,
        payload_bytes,
        quality,
        quality_reason,
        attrs["gender"].prediction,
        attrs["gender"].confidence,
        processing_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
    )
