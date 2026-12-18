"""Centralized application settings and calibrated constants."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_INDEX_PATH = BASE_DIR / "frontend" / "index.html"


@dataclass(frozen=True)
class Settings:
    # Paths
    base_dir: Path = BASE_DIR
    frontend_index_path: Path = FRONTEND_INDEX_PATH

    # Audio Decoding
    target_sr: int = 16000
    max_audio_seconds: float = 30.0
    min_audio_payload_bytes: int = 16
    ffmpeg_timeout_seconds: int = 10

    # Audio Quality Assessment
    min_duration_seconds: float = 0.5
    degraded_duration_seconds: float = 1.5
    min_active_speech_seconds: float = 0.45
    degraded_active_speech_seconds: float = 1.2
    silence_rms_threshold: float = 5e-5
    silence_peak_threshold: float = 2e-4
    clipping_level: float = 0.99
    severe_clipping_ratio: float = 0.15
    moderate_clipping_ratio: float = 0.02

    frame_window_seconds: float = 0.020
    frame_hop_seconds: float = 0.010
    speech_band_low_hz: float = 80.0
    flatness_band_low_hz: float = 120.0
    speech_band_high_hz: float = 3800.0
    tone_db_std_max: float = 1.0
    tone_top_bins: int = 6
    tone_top_power_ratio_min: float = 0.85

    active_energy_floor: float = 5e-5
    active_energy_p90_ratio: float = 0.15
    active_flatness_max: float = 0.45
    active_voice_band_ratio_min: float = 0.45

    severe_snr_db: float = 3.0
    degraded_snr_db: float = 12.0
    degraded_flatness_max: float = 0.30
    low_volume_hard_dbfs: float = -68.0
    low_volume_soft_dbfs: float = -45.0
    low_volume_clean_snr_db: float = 20.0

    # Gender Inference & Calibration
    gender_model_repo: str = "Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2"
    gender_model_filename: str = "onnx/model_quantized.onnx"
    gender_model_path_env: str = "DIALFLO_GENDER_MODEL_PATH"
    gender_id2label: dict[int, str] = field(default_factory=lambda: {0: "male", 1: "female"})

    max_infer_seconds: float = 5.0
    window_hop_seconds: float = 0.25
    softmax_temperature: float = 1.4
    unknown_threshold: float = 0.65
    degraded_confidence_scale: float = 0.85
    degraded_confidence_cap: float = 0.88
    onnx_max_intra_threads: int = 2

    # Language Identification (VoxLingua107 ONNX)
    enable_language_id: bool = field(
        default_factory=lambda: os.getenv("DIALFLO_ENABLE_LANGUAGE", "true").lower() in {"1", "true", "yes"}
    )
    language_model_repo: str = "christopherthompson81/voxlingua107-lid-onnx"
    language_model_filename: str = "voxlingua107.onnx"
    language_int8_filename: str = "voxlingua107_int8.onnx"
    language_map_filename: str = "lang_map.json"
    language_model_path_env: str = "DIALFLO_LANGUAGE_MODEL_PATH"
    language_softmax_temperature: float = 1.1
    language_unknown_threshold: float = 0.65
    language_max_seconds: float = 3.0
    language_min_seconds: float = 1.0
    language_short_clip_seconds: float = 2.0
    language_short_clip_scale: float = 0.78

    # FastAPI Service
    app_title: str = "Caller Attribute Inference"
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("DIALFLO_MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))
    )
    upload_read_chunk_bytes: int = 256 * 1024

    # WebSocket Streaming (/ws/analyze)
    ws_max_buffer_seconds: float = 6.0
    ws_min_infer_seconds: float = 0.5
    ws_step_seconds: float = 0.5
    ws_language_min_seconds: float = 1.2
    ws_max_chunk_bytes: int = 1024 * 1024
    ws_min_sample_rate: int = 8000
    ws_max_sample_rate: int = 96000
    ws_quality_weights: dict[str, float] = field(
        default_factory=lambda: {"good": 1.0, "degraded": 0.45, "insufficient": 0.0}
    )
    ws_ema_base_alpha: float = 0.65


settings = Settings()

# Module-level exports derived from `settings`
TARGET_SR = settings.target_sr
MAX_AUDIO_SECONDS = settings.max_audio_seconds
MIN_AUDIO_PAYLOAD_BYTES = settings.min_audio_payload_bytes
FFMPEG_TIMEOUT_SECONDS = settings.ffmpeg_timeout_seconds

MIN_DURATION_SECONDS = settings.min_duration_seconds
DEGRADED_DURATION_SECONDS = settings.degraded_duration_seconds
MIN_ACTIVE_SPEECH_SECONDS = settings.min_active_speech_seconds
DEGRADED_ACTIVE_SPEECH_SECONDS = settings.degraded_active_speech_seconds
SILENCE_RMS_THRESHOLD = settings.silence_rms_threshold
SILENCE_PEAK_THRESHOLD = settings.silence_peak_threshold
CLIPPING_LEVEL = settings.clipping_level
SEVERE_CLIPPING_RATIO = settings.severe_clipping_ratio
MODERATE_CLIPPING_RATIO = settings.moderate_clipping_ratio

FRAME_WINDOW_SECONDS = settings.frame_window_seconds
FRAME_HOP_SECONDS = settings.frame_hop_seconds
SPEECH_BAND_LOW_HZ = settings.speech_band_low_hz
FLATNESS_BAND_LOW_HZ = settings.flatness_band_low_hz
SPEECH_BAND_HIGH_HZ = settings.speech_band_high_hz
TONE_DB_STD_MAX = settings.tone_db_std_max
TONE_TOP_BINS = settings.tone_top_bins
TONE_TOP_POWER_RATIO_MIN = settings.tone_top_power_ratio_min

ACTIVE_ENERGY_FLOOR = settings.active_energy_floor
ACTIVE_ENERGY_P90_RATIO = settings.active_energy_p90_ratio
ACTIVE_FLATNESS_MAX = settings.active_flatness_max
ACTIVE_VOICE_BAND_RATIO_MIN = settings.active_voice_band_ratio_min

SEVERE_SNR_DB = settings.severe_snr_db
DEGRADED_SNR_DB = settings.degraded_snr_db
DEGRADED_FLATNESS_MAX = settings.degraded_flatness_max
LOW_VOLUME_HARD_DBFS = settings.low_volume_hard_dbfs
LOW_VOLUME_SOFT_DBFS = settings.low_volume_soft_dbfs
LOW_VOLUME_CLEAN_SNR_DB = settings.low_volume_clean_snr_db

GENDER_MODEL_REPO = settings.gender_model_repo
GENDER_MODEL_FILENAME = settings.gender_model_filename
GENDER_MODEL_PATH_ENV = settings.gender_model_path_env
GENDER_ID2LABEL = settings.gender_id2label

MAX_INFER_SECONDS = settings.max_infer_seconds
WINDOW_HOP_SECONDS = settings.window_hop_seconds
SOFTMAX_TEMPERATURE = settings.softmax_temperature
UNKNOWN_THRESHOLD = settings.unknown_threshold
DEGRADED_CONFIDENCE_SCALE = settings.degraded_confidence_scale
DEGRADED_CONFIDENCE_CAP = settings.degraded_confidence_cap
ONNX_MAX_INTRA_THREADS = settings.onnx_max_intra_threads

ENABLE_LANGUAGE_ID = settings.enable_language_id
LANGUAGE_MODEL_REPO = settings.language_model_repo
LANGUAGE_MODEL_FILENAME = settings.language_model_filename
LANGUAGE_INT8_FILENAME = settings.language_int8_filename
LANGUAGE_MAP_FILENAME = settings.language_map_filename
LANGUAGE_MODEL_PATH_ENV = settings.language_model_path_env
LANGUAGE_SOFTMAX_TEMPERATURE = settings.language_softmax_temperature
LANGUAGE_UNKNOWN_THRESHOLD = settings.language_unknown_threshold
LANGUAGE_MAX_SECONDS = settings.language_max_seconds
LANGUAGE_MIN_SECONDS = settings.language_min_seconds
LANGUAGE_SHORT_CLIP_SECONDS = settings.language_short_clip_seconds
LANGUAGE_SHORT_CLIP_SCALE = settings.language_short_clip_scale

APP_TITLE = settings.app_title
LOG_LEVEL = settings.log_level
MAX_UPLOAD_BYTES = settings.max_upload_bytes
UPLOAD_READ_CHUNK_BYTES = settings.upload_read_chunk_bytes

WS_MAX_BUFFER_SECONDS = settings.ws_max_buffer_seconds
WS_MIN_INFER_SECONDS = settings.ws_min_infer_seconds
WS_STEP_SECONDS = settings.ws_step_seconds
WS_LANGUAGE_MIN_SECONDS = settings.ws_language_min_seconds
WS_MAX_CHUNK_BYTES = settings.ws_max_chunk_bytes
WS_MIN_SAMPLE_RATE = settings.ws_min_sample_rate
WS_MAX_SAMPLE_RATE = settings.ws_max_sample_rate
WS_QUALITY_WEIGHTS = settings.ws_quality_weights
WS_EMA_BASE_ALPHA = settings.ws_ema_base_alpha
