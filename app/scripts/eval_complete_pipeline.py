"""End-to-end evaluation of the production POST /analyze pipeline on real speech.

Evaluates the actual FastAPI service (`load_audio` -> `analyze_audio_quality` ->
`Predictor.predict` for gender + INT8 language) on 200 Google FLEURS dev clips
(100 en_us + 100 hi_in, 50 MALE + 50 FEMALE each) plus 5s real-speech WAV &
WebM/Opus latency checks and exact process RSS memory measurements.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.settings import TARGET_SR  # noqa: E402
from app.helpers.decoder import load_audio  # noqa: E402
from app.helpers.signal import select_active_window  # noqa: E402
from app.scripts.benchmark_gender_models import (  # noqa: E402
    _expected_calibration_error,
    _load_fleurs_dev_samples,
)
from app.service.inference import Predictor  # noqa: E402
from app.tests.test_audio import _encode_wav_bytes, _encode_with_ffmpeg  # noqa: E402


def _measure_rss_mb(mode: str) -> dict[str, float]:
    """Measure process RSS in a fresh Python process for baseline / gender-only / full."""
    code = {
        "baseline_imports": (
            "import os, psutil; "
            "from fastapi import FastAPI; "
            "import numpy, scipy, soundfile, onnxruntime; "
            "p = psutil.Process(os.getpid()); "
            "print(round(p.memory_info().rss / (1024*1024), 2))"
        ),
        "gender_only": (
            "import os, psutil; "
            "from app.service.inference import Predictor; "
            "pred = Predictor(enable_language=False); "
            "p = psutil.Process(os.getpid()); "
            "print(round(p.memory_info().rss / (1024*1024), 2))"
        ),
        "gender_plus_language": (
            "import os, psutil; "
            "from app.service.inference import Predictor; "
            "pred = Predictor(enable_language=True); "
            "p = psutil.Process(os.getpid()); "
            "print(round(p.memory_info().rss / (1024*1024), 2))"
        ),
    }[mode]
    out = subprocess.check_output([sys.executable, "-c", code], cwd=str(ROOT), text=True)
    return float(out.strip().splitlines()[-1])


def _summarize_attr(records: list[dict], attr_key: str, true_key: str, labels: list[str]) -> dict:
    total = len(records)
    known = [r for r in records if r[f"{attr_key}_pred"] != "unknown"]
    unknown_cnt = total - len(known)

    y_true_known = [r[true_key] for r in known]
    y_pred_known = [r[f"{attr_key}_pred"] for r in known]
    correct_known = np.array([1.0 if a == b else 0.0 for a, b in zip(y_true_known, y_pred_known)], dtype=np.float64)
    conf_known = np.array([r[f"{attr_key}_conf"] for r in known], dtype=np.float64)
    all_conf = np.array([r[f"{attr_key}_conf"] for r in records], dtype=np.float64)

    # For language (107 classes), restrict macro_f1/recall to target labels (en, hi)
    acc_known = float(accuracy_score(y_true_known, y_pred_known)) if known else 0.0
    end_to_end_acc = float(sum(1 for r in records if r[f"{attr_key}_pred"] == r[true_key]) / total) if total else 0.0
    macro_f1_known = (
        float(f1_score(y_true_known, y_pred_known, labels=labels, average="macro", zero_division=0))
        if known
        else 0.0
    )
    recalls = (
        recall_score(y_true_known, y_pred_known, labels=labels, average=None, zero_division=0)
        if known
        else [0.0 for _ in labels]
    )

    return {
        "n_total": total,
        "n_predicted": len(known),
        "unknown_count": unknown_cnt,
        "coverage": round(len(known) / total, 4) if total else 0.0,
        "selective_accuracy": round(acc_known, 4),
        "end_to_end_accuracy": round(end_to_end_acc, 4),
        "selective_macro_f1": round(macro_f1_known, 4),
        "recall_by_class_known": {lbl: round(float(rec), 4) for lbl, rec in zip(labels, recalls)},
        "ece_known": round(_expected_calibration_error(correct_known, conf_known), 4),
        "mean_conf_known": round(float(np.mean(conf_known)), 4) if known else 0.0,
        "mean_conf_all": round(float(np.mean(all_conf)), 4) if total else 0.0,
    }


def main() -> None:
    print("Measuring isolated process RSS memory footprint...")
    rss_baseline = _measure_rss_mb("baseline_imports")
    rss_gender = _measure_rss_mb("gender_only")
    rss_full = _measure_rss_mb("gender_plus_language")

    from app.main import app, predictor  # noqa: E402
    from app.service.inference import resolve_language_assets, resolve_model_path  # noqa: E402

    gender_size_mb = round(resolve_model_path().stat().st_size / (1024 * 1024), 2)
    lang_path, _ = resolve_language_assets()
    lang_size_mb = round(lang_path.stat().st_size / (1024 * 1024), 2)

    print(
        f"RSS Memory: baseline={rss_baseline:.1f} MB | gender_only={rss_gender:.1f} MB "
        f"(+{rss_gender - rss_baseline:.1f} MB) | full={rss_full:.1f} MB "
        f"(+{rss_full - rss_gender:.1f} MB for language)"
    )

    print("Loading 200 real Google FLEURS dev samples (100 en_us + 100 hi_in)...")
    samples = _load_fleurs_dev_samples()
    gender_only_pred = Predictor(enable_language=False)

    client = TestClient(app)
    records: list[dict] = []
    gender_parity_mismatches = 0
    quality_counts: Counter[str] = Counter()
    lang_error_pairs: Counter[str] = Counter()

    # Warmup API
    warm_wav = _encode_wav_bytes(samples[0]["wave"], sr=TARGET_SR)
    _ = client.post("/analyze", files={"audio": ("warm.wav", warm_wav, "audio/wav")})

    for s in samples:
        wav_bytes = _encode_wav_bytes(s["wave"], sr=TARGET_SR)
        t0 = time.perf_counter()
        res = client.post("/analyze", files={"audio": (s["filename"], wav_bytes, "audio/wav")})
        http_ms = (time.perf_counter() - t0) * 1000.0
        assert res.status_code == 200
        body = res.json()

        # Verify gender inference matches standalone gender-only Predictor identically
        decoded_w, decoded_sr = load_audio(wav_bytes)
        standalone_g = gender_only_pred.predict_gender(
            decoded_w, decoded_sr, quality=body["audio_quality"]
        )
        if (
            standalone_g.prediction != body["gender"]["prediction"]
            or abs(standalone_g.confidence - body["gender"]["confidence"]) > 1e-6
        ):
            gender_parity_mismatches += 1

        true_lang = "en" if s["lang"] == "en_us" else "hi"
        quality_counts[body["audio_quality"]] += 1
        if body["language"]["prediction"] not in {true_lang, "unknown"}:
            lang_error_pairs[f"{true_lang}->{body['language']['prediction']}"] += 1

        records.append(
            {
                "lang_split": s["lang"],
                "split": s["split"],
                "filename": s["filename"],
                "duration_s": round(len(s["wave"]) / TARGET_SR, 2),
                "audio_quality": body["audio_quality"],
                "processing_ms": body["processing_ms"],
                "http_ms": round(http_ms, 2),
                "true_gender": s["gender"],
                "gender_pred": body["gender"]["prediction"],
                "gender_conf": body["gender"]["confidence"],
                "true_lang": true_lang,
                "language_pred": body["language"]["prediction"],
                "language_conf": body["language"]["confidence"],
            }
        )

    # Measure standardized 5.0-second real-speech API latency (10 en_us + 10 hi_in clips trimmed to 5.0s)
    real_5s_wav_ms = []
    real_5s_webm_ms = []
    five_sec_subset = [s for s in samples if len(s["wave"]) >= 5 * TARGET_SR][:20]
    for s in five_sec_subset:
        clip_5s = select_active_window(s["wave"], TARGET_SR, max_seconds=5.0)
        wav_5s = _encode_wav_bytes(clip_5s, sr=TARGET_SR)
        webm_5s = _encode_with_ffmpeg(wav_5s, fmt="webm", codec="libopus")

        t0 = time.perf_counter()
        r_wav = client.post("/analyze", files={"audio": ("clip5s.wav", wav_5s, "audio/wav")})
        real_5s_wav_ms.append((time.perf_counter() - t0) * 1000.0)
        assert r_wav.status_code == 200

        t1 = time.perf_counter()
        r_webm = client.post("/analyze", files={"audio": ("clip5s.webm", webm_5s, "audio/webm")})
        real_5s_webm_ms.append((time.perf_counter() - t1) * 1000.0)
        assert r_webm.status_code == 200

    proc_ms_all = np.array([r["processing_ms"] for r in records], dtype=np.float64)
    http_ms_all = np.array([r["http_ms"] for r in records], dtype=np.float64)

    summary = {
        "memory_and_footprint": {
            "gender_model_mb": gender_size_mb,
            "language_model_int8_mb": lang_size_mb,
            "total_model_disk_mb": round(gender_size_mb + lang_size_mb, 2),
            "rss_baseline_imports_mb": rss_baseline,
            "rss_gender_only_mb": rss_gender,
            "rss_full_pipeline_mb": rss_full,
            "rss_gender_delta_mb": round(rss_gender - rss_baseline, 2),
            "rss_language_delta_mb": round(rss_full - rss_gender, 2),
        },
        "gender_independence_check": {
            "mismatches_vs_gender_only": gender_parity_mismatches,
            "identical_to_standalone": gender_parity_mismatches == 0,
        },
        "audio_quality_distribution": dict(quality_counts),
        "latency": {
            "fleurs_full_utterances_200": {
                "api_processing_ms_p50": round(float(np.percentile(proc_ms_all, 50)), 2),
                "api_processing_ms_p95": round(float(np.percentile(proc_ms_all, 95)), 2),
                "http_e2e_ms_p50": round(float(np.percentile(http_ms_all, 50)), 2),
                "http_e2e_ms_p95": round(float(np.percentile(http_ms_all, 95)), 2),
            },
            "real_5s_wav_n20": {
                "http_e2e_ms_p50": round(float(np.percentile(real_5s_wav_ms, 50)), 2),
                "http_e2e_ms_p95": round(float(np.percentile(real_5s_wav_ms, 95)), 2),
                "max_ms": round(float(np.max(real_5s_wav_ms)), 2),
            },
            "real_5s_webm_opus_n20": {
                "http_e2e_ms_p50": round(float(np.percentile(real_5s_webm_ms, 50)), 2),
                "http_e2e_ms_p95": round(float(np.percentile(real_5s_webm_ms, 95)), 2),
                "max_ms": round(float(np.max(real_5s_webm_ms)), 2),
            },
        },
        "gender_metrics": {
            "all_200": _summarize_attr(records, "gender", "true_gender", ["male", "female"]),
            "en_us_100": _summarize_attr(
                [r for r in records if r["lang_split"] == "en_us"], "gender", "true_gender", ["male", "female"]
            ),
            "hi_in_100": _summarize_attr(
                [r for r in records if r["lang_split"] == "hi_in"], "gender", "true_gender", ["male", "female"]
            ),
            "held_out_140": _summarize_attr(
                [r for r in records if r["split"] == "eval"], "gender", "true_gender", ["male", "female"]
            ),
        },
        "language_metrics": {
            "all_200": _summarize_attr(records, "language", "true_lang", ["en", "hi"]),
            "en_us_100": _summarize_attr(
                [r for r in records if r["lang_split"] == "en_us"], "language", "true_lang", ["en"]
            ),
            "hi_in_100": _summarize_attr(
                [r for r in records if r["lang_split"] == "hi_in"], "language", "true_lang", ["hi"]
            ),
            "held_out_140": _summarize_attr(
                [r for r in records if r["split"] == "eval"], "language", "true_lang", ["en", "hi"]
            ),
            "top_misclassifications": dict(lang_error_pairs.most_common(10)),
        },
    }

    out_path = Path(__file__).resolve().parents[1] / "results" / "complete_pipeline_eval.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
