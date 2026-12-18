"""Gender attribute inference using Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2.

The model is an INT8-quantized ECAPA-TDNN ONNX graph (~15.3 MB, MIT license)
that expects raw 16 kHz mono float32 audio (`do_normalize=false`, since 80-bin
log-mel extraction and CMN are inside the ONNX graph) and outputs logits for
`0: male`, `1: female`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from app.helpers.decoder import TARGET_SR
from app.helpers.signal import (
    apply_quality_calibration,
    calibrated_softmax,
    select_active_window,
)
from app.models import Attribute

MODEL_REPO = "Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2"
MODEL_FILENAME = "onnx/model_quantized.onnx"
ID2LABEL = {0: "male", 1: "female"}

# Calibrated defaults informed by Google FLEURS en_us + hi_in validation:
# - 6s active speech window bounds CPU p95 inference latency under ~200 ms.
# - Temperature 1.4 softens overconfident binary logits without hurting ranking.
MAX_INFER_SECONDS = 6.0
SOFTMAX_TEMPERATURE = 1.4
UNKNOWN_THRESHOLD = 0.65


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve local ONNX weights or download public weights once to the HF cache."""
    env_override = os.getenv("DIALFLO_GENDER_MODEL_PATH")
    candidate = model_path or env_override
    if candidate:
        resolved = Path(candidate)
        if not resolved.is_file():
            raise FileNotFoundError(f"ONNX gender model not found at {resolved}")
        return resolved
    return Path(hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME))


class Predictor:
    """Load the ECAPA-TDNN INT8 ONNX session once and reuse across requests."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        temperature: float = SOFTMAX_TEMPERATURE,
        unknown_threshold: float = UNKNOWN_THRESHOLD,
        max_infer_seconds: float = MAX_INFER_SECONDS,
    ) -> None:
        self.temperature = temperature
        self.unknown_threshold = unknown_threshold
        self.max_infer_seconds = max_infer_seconds

        resolved_path = resolve_model_path(model_path)
        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        cpu_count = os.cpu_count() or 4
        sess_opts.intra_op_num_threads = min(4, max(1, cpu_count))

        self.session = ort.InferenceSession(
            str(resolved_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((1, TARGET_SR), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    def predict_gender(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
    ) -> Attribute:
        """Infer gender ('male' | 'female' | 'unknown') with calibrated confidence."""
        if quality == "insufficient" or sr <= 0 or wave.size == 0:
            return Attribute(prediction="unknown", confidence=0.0)

        window = select_active_window(wave, sr, max_seconds=self.max_infer_seconds)
        if window.size < int(0.45 * sr):
            return Attribute(prediction="unknown", confidence=0.0)

        logits = self.session.run(None, {self.input_name: window[None, :]})[0][0]
        probs = calibrated_softmax(logits, temperature=self.temperature)
        best_idx = int(np.argmax(probs))
        raw_label = ID2LABEL[best_idx]
        raw_conf = float(probs[best_idx])

        label, conf = apply_quality_calibration(
            raw_label=raw_label,
            raw_confidence=raw_conf,
            quality=quality,
            unknown_threshold=self.unknown_threshold,
        )
        return Attribute(prediction=label, confidence=conf)

    def predict(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
    ) -> dict[str, Attribute]:
        """Return attribute predictions matching the AnalyzeResponse contract."""
        return {
            "gender": self.predict_gender(wave, sr, quality=quality),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }
