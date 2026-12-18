"""Pydantic request/response schemas for the Caller Attribute Inference API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Attribute(BaseModel):
    prediction: str = "unknown"
    confidence: float = 0.0


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: Attribute = Field(default_factory=Attribute)
    age_bracket: Attribute = Field(default_factory=Attribute)
    language: Attribute = Field(default_factory=Attribute)
    processing_ms: int = 0
    audio_quality: str = "insufficient"  # good | degraded | insufficient


class StreamAnalyzeResponse(AnalyzeResponse):
    type: str = "prediction"
    buffered_seconds: float = 0.0
    is_final: bool = False
