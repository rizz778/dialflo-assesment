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

from app.core.config import (
    GENDER_ID2LABEL,
    GENDER_MODEL_FILENAME,
    GENDER_MODEL_PATH_ENV,
    GENDER_MODEL_REPO,
    MAX_INFER_SECONDS,
    MIN_ACTIVE_SPEECH_SECONDS,
    ONNX_MAX_INTRA_THREADS,
    SOFTMAX_TEMPERATURE,
    TARGET_SR,
    UNKNOWN_THRESHOLD,
)
from app.core.schemas import Attribute
from app.helpers.signal import (
    apply_quality_calibration,
    calibrated_softmax,
    select_active_window,
)

MODEL_REPO = GENDER_MODEL_REPO
MODEL_FILENAME = GENDER_MODEL_FILENAME
ID2LABEL = GENDER_ID2LABEL


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve local ONNX weights or download public weights once to the HF cache."""
    env_override = os.getenv(GENDER_MODEL_PATH_ENV)
    candidate = model_path or env_override
    if candidate:
        resolved = Path(candidate)
        if not resolved.is_file():
            raise FileNotFoundError(f"ONNX gender model not found at {resolved}")
        return resolved
    try:
        return Path(
            hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILENAME,
                local_files_only=True,
            )
        )
    except Exception:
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
        cpu_count = os.cpu_count() or ONNX_MAX_INTRA_THREADS
        sess_opts.intra_op_num_threads = min(ONNX_MAX_INTRA_THREADS, max(1, cpu_count))
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "1")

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
        if window.size < int(MIN_ACTIVE_SPEECH_SECONDS * sr):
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
