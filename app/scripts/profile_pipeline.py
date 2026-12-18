"""Stage-by-stage latency profiler for POST /analyze.

Measures cold startup, warm p50, and warm p95 across:
  1. Upload read / HTTP handling
  2. In-memory audio decoding (load_audio)
  3. Quality gate (analyze_audio_quality)
  4. Preprocessing (select_active_window)
  5. ONNX inference + calibration
  6. End-to-end POST /analyze HTTP wall time
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import TARGET_SR  # noqa: E402
from app.helpers.decoder import load_audio  # noqa: E402
from app.helpers.signal import (  # noqa: E402
    apply_quality_calibration,
    calibrated_softmax,
    select_active_window,
)
from app.service.audio import analyze_audio_quality  # noqa: E402
from app.service.inference import GENDER_ID2LABEL, Predictor  # noqa: E402
from app.tests.test_audio import (  # noqa: E402
    _encode_wav_bytes,
    _encode_with_ffmpeg,
    _make_speech_like_wave,
)


def _summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def _profile_stages(predictor: Predictor, payload: bytes, filename: str, mime: str, client: TestClient, runs: int = 25) -> dict:
    stage_times: dict[str, list[float]] = {
        "decode_ms": [],
        "quality_ms": [],
        "preprocess_ms": [],
        "inference_ms": [],
        "postprocess_ms": [],
        "stage_sum_ms": [],
        "http_e2e_ms": [],
        "reported_processing_ms": [],
    }

    # Warmup 3 runs before collecting warm metrics
    for _ in range(3):
        wave, sr = load_audio(payload)
        rep = analyze_audio_quality(wave, sr)
        _ = predictor.predict(wave, sr, quality=rep.quality)
        _ = client.post("/analyze", files={"audio": (filename, payload, mime)})

    for _ in range(runs):
        t0 = time.perf_counter()
        wave, sr = load_audio(payload)
        t1 = time.perf_counter()
        rep = analyze_audio_quality(wave, sr)
        t2 = time.perf_counter()
        window = select_active_window(wave, sr, max_seconds=predictor.max_infer_seconds)
        inp = window[None, :]
        t3 = time.perf_counter()
        logits = predictor.session.run(None, {predictor.input_name: inp})[0][0]
        t4 = time.perf_counter()
        probs = calibrated_softmax(logits, temperature=predictor.temperature)
        idx = int(np.argmax(probs))
        _ = apply_quality_calibration(
            GENDER_ID2LABEL[idx],
            float(probs[idx]),
            rep.quality,
            unknown_threshold=predictor.unknown_threshold,
        )
        t5 = time.perf_counter()

        stage_times["decode_ms"].append((t1 - t0) * 1000.0)
        stage_times["quality_ms"].append((t2 - t1) * 1000.0)
        stage_times["preprocess_ms"].append((t3 - t2) * 1000.0)
        stage_times["inference_ms"].append((t4 - t3) * 1000.0)
        stage_times["postprocess_ms"].append((t5 - t4) * 1000.0)
        stage_times["stage_sum_ms"].append((t5 - t0) * 1000.0)

        h0 = time.perf_counter()
        res = client.post("/analyze", files={"audio": (filename, payload, mime)})
        h1 = time.perf_counter()
        assert res.status_code == 200
        stage_times["http_e2e_ms"].append((h1 - h0) * 1000.0)
        stage_times["reported_processing_ms"].append(float(res.json()["processing_ms"]))

    return {k: _summarize(v) for k, v in stage_times.items()}


def main() -> None:
    # Measure cold Predictor startup
    t_cold0 = time.perf_counter()
    from app.main import app, predictor  # noqa: E402
    cold_import_init_ms = (time.perf_counter() - t_cold0) * 1000.0

    client = TestClient(app)

    wave_5s_16k = _make_speech_like_wave(duration_s=5.0, sr=TARGET_SR, f0=135.0)
    wav_5s_16k = _encode_wav_bytes(wave_5s_16k, sr=TARGET_SR)

    wave_5s_48k = _make_speech_like_wave(duration_s=5.0, sr=48000, f0=135.0)
    stereo_48k = np.column_stack([wave_5s_48k, wave_5s_48k * 0.8])
    wav_5s_48k_stereo = _encode_wav_bytes(stereo_48k, sr=48000)
    webm_5s_opus = _encode_with_ffmpeg(wav_5s_48k_stereo, fmt="webm", codec="libopus")

    wave_12s_16k = _make_speech_like_wave(duration_s=12.0, sr=TARGET_SR, f0=135.0)
    wav_12s_16k = _encode_wav_bytes(wave_12s_16k, sr=TARGET_SR)

    # First-request HTTP latency (after app import warmup)
    t_req0 = time.perf_counter()
    first_res = client.post("/analyze", files={"audio": ("cold_first.wav", wav_5s_16k, "audio/wav")})
    first_req_ms = (time.perf_counter() - t_req0) * 1000.0
    assert first_res.status_code == 200

    results = {
        "cold_start": {
            "app_import_and_predictor_warmup_ms": round(cold_import_init_ms, 2),
            "first_http_analyze_ms": round(first_req_ms, 2),
        },
        "wav_5s_16k_mono": _profile_stages(predictor, wav_5s_16k, "5s_16k.wav", "audio/wav", client),
        "wav_5s_48k_stereo": _profile_stages(predictor, wav_5s_48k_stereo, "5s_48k.wav", "audio/wav", client),
        "webm_5s_opus": _profile_stages(predictor, webm_5s_opus, "5s.webm", "audio/webm", client),
        "wav_12s_16k_mono": _profile_stages(predictor, wav_12s_16k, "12s_16k.wav", "audio/wav", client),
    }

    out_name = sys.argv[1] if len(sys.argv) > 1 else "profile_latest.json"
    out_path = Path(__file__).resolve().parents[1] / "results" / out_name
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
