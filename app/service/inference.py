"""Caller attribute inference for gender (primary) and language (secondary).

- Gender: `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2` (INT8 ECAPA-TDNN,
  ~15.3 MB, MIT license).
- Language: `christopherthompson81/voxlingua107-lid-onnx` (ECAPA-TDNN, Apache-2.0),
  dynamically quantized to INT8 (~22.0 MB, excluding the 2 frontend DFT Conv1D
  nodes) and cached locally for fast CPU execution.

Gender inference remains completely independent of language identification.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from app.core.schemas import Attribute
from app.core.settings import (
    ENABLE_LANGUAGE_ID,
    GENDER_ID2LABEL,
    GENDER_MODEL_FILENAME,
    GENDER_MODEL_PATH_ENV,
    GENDER_MODEL_REPO,
    LANGUAGE_INT8_FILENAME,
    LANGUAGE_MAP_FILENAME,
    LANGUAGE_MAX_SECONDS,
    LANGUAGE_MIN_SECONDS,
    LANGUAGE_MODEL_FILENAME,
    LANGUAGE_MODEL_PATH_ENV,
    LANGUAGE_MODEL_REPO,
    LANGUAGE_SHORT_CLIP_SCALE,
    LANGUAGE_SHORT_CLIP_SECONDS,
    LANGUAGE_SOFTMAX_TEMPERATURE,
    LANGUAGE_UNKNOWN_THRESHOLD,
    MAX_INFER_SECONDS,
    MIN_ACTIVE_SPEECH_SECONDS,
    ONNX_MAX_INTRA_THREADS,
    SOFTMAX_TEMPERATURE,
    TARGET_SR,
    UNKNOWN_THRESHOLD,
)
from app.helpers.signal import (
    apply_quality_calibration,
    calibrated_softmax,
    select_active_window,
)

logger = logging.getLogger("dialflo.inference")

MODEL_REPO = GENDER_MODEL_REPO
MODEL_FILENAME = GENDER_MODEL_FILENAME
ID2LABEL = GENDER_ID2LABEL


def _download_hf_file(repo_id: str, filename: str) -> Path:
    """Resolve a Hugging Face Hub file from local cache first, else download once."""
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True))
    except Exception:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve local gender ONNX weights or download public weights once."""
    env_override = os.getenv(GENDER_MODEL_PATH_ENV)
    candidate = model_path or env_override
    if candidate:
        resolved = Path(candidate)
        if not resolved.is_file():
            raise FileNotFoundError(f"ONNX gender model not found at {resolved}")
        return resolved
    return _download_hf_file(MODEL_REPO, MODEL_FILENAME)


def resolve_language_assets(
    model_path: str | Path | None = None,
    lang_map_path: str | Path | None = None,
) -> tuple[Path, dict[int, str]]:
    """Resolve INT8 VoxLingua107 ONNX weights (quantizing once if needed) and ISO map."""
    map_file = Path(lang_map_path) if lang_map_path else _download_hf_file(LANGUAGE_MODEL_REPO, LANGUAGE_MAP_FILENAME)
    raw_map = json.loads(map_file.read_text(encoding="utf-8"))
    if isinstance(raw_map, dict):
        id2iso = {
            int(k): (v["iso"] if isinstance(v, dict) else str(v))
            for k, v in raw_map.items()
        }
    else:
        id2iso = {
            i: (v["iso"] if isinstance(v, dict) else str(v))
            for i, v in enumerate(raw_map)
        }

    env_override = os.getenv(LANGUAGE_MODEL_PATH_ENV)
    candidate = model_path or env_override
    if candidate:
        resolved = Path(candidate)
        if not resolved.is_file():
            raise FileNotFoundError(f"ONNX language model not found at {resolved}")
        return resolved, id2iso

    fp32_path = _download_hf_file(LANGUAGE_MODEL_REPO, LANGUAGE_MODEL_FILENAME)
    int8_path = fp32_path.with_name(LANGUAGE_INT8_FILENAME)
    if int8_path.is_file():
        return int8_path, id2iso

    try:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_path = fp32_path.with_name(f"{LANGUAGE_INT8_FILENAME}.tmp")
        proto = onnx.load(str(fp32_path))
        # Exclude the 2 frontend cosine/sine DFT Conv1D nodes to preserve STFT accuracy.
        dft_convs = [n.name for n in proto.graph.node if n.op_type == "Conv"][:2]
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(tmp_path),
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=dft_convs,
        )
        tmp_path.replace(int8_path)
        return int8_path, id2iso
    except Exception as exc:
        logger.warning("Using FP32 VoxLingua107 fallback (INT8 quantization skipped: %s)", exc)
        return fp32_path, id2iso


def _create_cpu_session(model_path: Path) -> ort.InferenceSession:
    sess_opts = ort.SessionOptions()
    sess_opts.inter_op_num_threads = 1
    cpu_count = os.cpu_count() or ONNX_MAX_INTRA_THREADS
    sess_opts.intra_op_num_threads = min(ONNX_MAX_INTRA_THREADS, max(1, cpu_count))
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )


class Predictor:
    """Load ONNX sessions once at startup and reuse safely across requests."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        temperature: float = SOFTMAX_TEMPERATURE,
        unknown_threshold: float = UNKNOWN_THRESHOLD,
        max_infer_seconds: float = MAX_INFER_SECONDS,
        enable_language: bool = ENABLE_LANGUAGE_ID,
        language_model_path: str | Path | None = None,
        language_map_path: str | Path | None = None,
        language_temperature: float = LANGUAGE_SOFTMAX_TEMPERATURE,
        language_unknown_threshold: float = LANGUAGE_UNKNOWN_THRESHOLD,
        language_max_seconds: float = LANGUAGE_MAX_SECONDS,
    ) -> None:
        self.temperature = temperature
        self.unknown_threshold = unknown_threshold
        self.max_infer_seconds = max_infer_seconds
        self.language_temperature = language_temperature
        self.language_unknown_threshold = language_unknown_threshold
        self.language_max_seconds = language_max_seconds

        resolved_path = resolve_model_path(model_path)
        self.session = _create_cpu_session(resolved_path)
        self.input_name = self.session.get_inputs()[0].name
        self._warmup(self.session, self.input_name, self.max_infer_seconds)

        self.language_session: ort.InferenceSession | None = None
        self.language_input_name: str | None = None
        self.language_id2iso: dict[int, str] = {}
        if enable_language:
            try:
                lang_path, id2iso = resolve_language_assets(
                    model_path=language_model_path,
                    lang_map_path=language_map_path,
                )
                self.language_session = _create_cpu_session(lang_path)
                self.language_input_name = self.language_session.get_inputs()[0].name
                self.language_id2iso = id2iso
                self._warmup(
                    self.language_session,
                    self.language_input_name,
                    self.language_max_seconds,
                )
            except Exception as exc:
                logger.warning("Language identification disabled due to load failure: %s", exc)
                self.language_session = None

    @staticmethod
    def _warmup(session: ort.InferenceSession, input_name: str, seconds: float) -> None:
        samples = max(TARGET_SR, int(round(seconds * TARGET_SR)))
        dummy = np.zeros((1, samples), dtype=np.float32)
        session.run(None, {input_name: dummy})

    def _infer_gender_window(self, window: np.ndarray, sr: int, quality: str) -> Attribute:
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

    def _infer_language_window(self, window: np.ndarray, sr: int, quality: str) -> Attribute:
        if self.language_session is None or self.language_input_name is None:
            return Attribute(prediction="unknown", confidence=0.0)
        lang_window = select_active_window(window, sr, max_seconds=self.language_max_seconds)
        if lang_window.size < int(LANGUAGE_MIN_SECONDS * sr):
            return Attribute(prediction="unknown", confidence=0.0)

        logits = self.language_session.run(
            None, {self.language_input_name: lang_window[None, :]}
        )[0][0]
        probs = calibrated_softmax(logits, temperature=self.language_temperature)
        best_idx = int(np.argmax(probs))
        raw_iso = self.language_id2iso.get(best_idx, "unknown")
        raw_conf = float(probs[best_idx])

        # Short windows (< 2.0s) carry higher uncertainty across 107 classes.
        if lang_window.size < int(LANGUAGE_SHORT_CLIP_SECONDS * sr):
            raw_conf *= LANGUAGE_SHORT_CLIP_SCALE

        label, conf = apply_quality_calibration(
            raw_label=raw_iso,
            raw_confidence=raw_conf,
            quality=quality,
            unknown_threshold=self.language_unknown_threshold,
        )
        return Attribute(prediction=label, confidence=conf)

    def predict_gender(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
    ) -> Attribute:
        """Infer gender ('male' | 'female' | 'unknown') independently of language."""
        if quality == "insufficient" or sr <= 0 or wave.size == 0:
            return Attribute(prediction="unknown", confidence=0.0)
        window = select_active_window(wave, sr, max_seconds=self.max_infer_seconds)
        return self._infer_gender_window(window, sr, quality)

    def predict_language(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
    ) -> Attribute:
        """Infer spoken language ISO code (or 'unknown') independently of gender."""
        if (
            self.language_session is None
            or quality == "insufficient"
            or sr <= 0
            or wave.size == 0
        ):
            return Attribute(prediction="unknown", confidence=0.0)
        window = select_active_window(wave, sr, max_seconds=self.language_max_seconds)
        return self._infer_language_window(window, sr, quality)

    def predict(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
    ) -> dict[str, Attribute]:
        """Return attribute predictions sharing one active-speech window."""
        if quality == "insufficient" or sr <= 0 or wave.size == 0:
            return {
                "gender": Attribute(prediction="unknown", confidence=0.0),
                "age_bracket": Attribute(),
                "language": Attribute(prediction="unknown", confidence=0.0),
            }

        window = select_active_window(wave, sr, max_seconds=self.max_infer_seconds)
        return {
            "gender": self._infer_gender_window(window, sr, quality),
            "age_bracket": Attribute(),
            "language": self._infer_language_window(window, sr, quality),
        }
