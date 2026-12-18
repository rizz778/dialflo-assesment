"""Reproducible held-out evaluation of the production FastAPI pipeline.

Evaluates the actual `POST /analyze` endpoint (single `app.state.predictor`
instance; zero duplicate inference or extra model sessions) on:
  - Google FLEURS `test` split (`en_us` and `hi_in`, disjoint from `dev` used
    for calibration/threshold selection), across 7 acoustic conditions:
    clean, 10 dB pink noise, 5 dB pink noise, 8 kHz telephony, 16 kbps Opus,
    2.0s active chunks, and 1.0s active chunks.
  - 20 negative/corrupt/oversized edge cases.

Saves machine-readable JSON/CSV results under `benchmarks/results/`.
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from huggingface_hub import hf_hub_download
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.apis.analyze as analyze_module  # noqa: E402
from app.core.settings import TARGET_SR  # noqa: E402
from app.helpers.decoder import find_ffmpeg, load_audio  # noqa: E402
from app.helpers.signal import select_active_window  # noqa: E402
from app.main import app  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SEED = 101
SAMPLES_PER_LANG = 100  # 50 MALE + 50 FEMALE per language -> 200 test samples total


def _encode_wav(wave: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _encode_opus_bytes(wave: np.ndarray, ffmpeg_exe: str, bitrate: str = "16k") -> bytes:
    wav_bytes = _encode_wav(wave, sr=TARGET_SR)
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            bitrate,
            "-f",
            "ogg",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        timeout=10,
        check=True,
    )
    return proc.stdout


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / TARGET_SR)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.sqrt(freqs[nz])
    scale[0] = 0.0
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    pink = pink / (np.sqrt(np.mean(pink**2)) + 1e-12)
    return pink.astype(np.float32)


def _add_noise_snr(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
    if sig_rms < 1e-8:
        return wave
    noise = _pink_noise(len(wave), rng)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    out = wave + noise * target_noise_rms
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def _telephony_8khz(wave: np.ndarray) -> np.ndarray:
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=TARGET_SR, output="sos")
    filtered = sosfiltfilt(sos, wave).astype(np.float32)
    down = resample_poly(filtered, 1, 2).astype(np.float32)
    up = resample_poly(down, 2, 1).astype(np.float32)
    if len(up) > len(wave):
        up = up[: len(wave)]
    elif len(up) < len(wave):
        up = np.pad(up, (0, len(wave) - len(up)))
    return up.astype(np.float32)


def _expected_calibration_error(correct: np.ndarray, conf: np.ndarray, n_bins: int = 10) -> float:
    if len(correct) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(correct)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _load_fleurs_test_samples() -> list[dict]:
    """Download Google FLEURS test metadata & audio tarballs and sample 200 balanced clips."""
    rng = np.random.default_rng(SEED)
    selected: list[dict] = []

    for lang in ("en_us", "hi_in"):
        tsv_path = hf_hub_download("google/fleurs", f"data/{lang}/test.tsv", repo_type="dataset")
        tar_path = hf_hub_download("google/fleurs", f"data/{lang}/audio/test.tar.gz", repo_type="dataset")

        by_gender: dict[str, list[dict]] = {"male": [], "female": []}
        with open(tsv_path, "r", encoding="utf-8") as fh:
            for row in csv.reader(fh, delimiter="	"):
                if len(row) < 7:
                    continue
                sentence_id = row[0].strip()
                filename = row[1].strip()
                num_samples = int(row[5]) if row[5].isdigit() else 0
                raw_gender = row[6].strip().upper()
                if raw_gender not in {"MALE", "FEMALE"}:
                    continue
                if num_samples < int(2.2 * TARGET_SR):
                    continue
                by_gender[raw_gender.lower()].append(
                    {
                        "lang_split": lang,
                        "true_lang": "en" if lang == "en_us" else "hi",
                        "sentence_id": sentence_id,
                        "filename": filename,
                        "true_gender": raw_gender.lower(),
                    }
                )

        per_class = SAMPLES_PER_LANG // 2
        lang_items: list[dict] = []
        for g in ("male", "female"):
            pool = by_gender[g]
            if len(pool) < per_class:
                raise RuntimeError(f"Insufficient {lang} test {g} samples: {len(pool)} < {per_class}")
            idx = rng.choice(len(pool), size=per_class, replace=False)
            for i in idx:
                lang_items.append(pool[int(i)])

        wanted = {item["filename"]: item for item in lang_items}
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name in wanted:
                    raw_bytes = tf.extractfile(member).read()
                    wave, sr = load_audio(raw_bytes, target_sr=TARGET_SR)
                    wanted[name]["wave"] = wave
                    wanted[name]["sr"] = sr
        selected.extend(lang_items)

    missing = [s["filename"] for s in selected if "wave" not in s]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} FLEURS test audio clips: {missing[:5]}")
    return selected


def _summarize_attribute(records: list[dict], attr: str, true_key: str, labels: list[str]) -> dict:
    total = len(records)
    known = [r for r in records if r[f"{attr}_pred"] != "unknown"]
    y_true_known = [r[true_key] for r in known]
    y_pred_known = [r[f"{attr}_pred"] for r in known]
    correct_known = np.array([1.0 if a == b else 0.0 for a, b in zip(y_true_known, y_pred_known)], dtype=np.float64)
    conf_known = np.array([r[f"{attr}_conf"] for r in known], dtype=np.float64)

    e2e_acc = sum(1 for r in records if r[f"{attr}_pred"] == r[true_key]) / total if total else 0.0
    sel_acc = float(accuracy_score(y_true_known, y_pred_known)) if known else 0.0
    sel_f1 = (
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
        "coverage": round(len(known) / total, 4) if total else 0.0,
        "end_to_end_accuracy": round(float(e2e_acc), 4),
        "selective_accuracy": round(sel_acc, 4),
        "selective_macro_f1": round(sel_f1, 4),
        "recall_known": {lbl: round(float(rec), 4) for lbl, rec in zip(labels, recalls)},
        "ece_known": round(_expected_calibration_error(correct_known, conf_known), 4),
    }


def _summarize_condition(condition: str, scope: str, records: list[dict]) -> dict:
    proc_ms = np.array([r["processing_ms"] for r in records], dtype=np.float64)
    http_ms = np.array([r["http_ms"] for r in records], dtype=np.float64)
    q_counts = Counter(r["audio_quality"] for r in records)
    n = len(records)

    g_labels = ["male", "female"]
    l_labels = ["en", "hi"]
    if scope == "en_us":
        l_labels = ["en"]
    elif scope == "hi_in":
        l_labels = ["hi"]

    g_stats = _summarize_attribute(records, "gender", "true_gender", g_labels)
    l_stats = _summarize_attribute(records, "language", "true_lang", l_labels)

    return {
        "condition": condition,
        "scope": scope,
        "n": n,
        "quality_good_pct": round(q_counts["good"] / n, 4),
        "quality_degraded_pct": round(q_counts["degraded"] / n, 4),
        "quality_insufficient_pct": round(q_counts["insufficient"] / n, 4),
        "gender_e2e_acc": g_stats["end_to_end_accuracy"],
        "gender_sel_acc": g_stats["selective_accuracy"],
        "gender_sel_macro_f1": g_stats["selective_macro_f1"],
        "gender_coverage": g_stats["coverage"],
        "gender_ece": g_stats["ece_known"],
        "gender_recall_known": g_stats["recall_known"],
        "lang_e2e_acc": l_stats["end_to_end_accuracy"],
        "lang_sel_acc": l_stats["selective_accuracy"],
        "lang_sel_macro_f1": l_stats["selective_macro_f1"],
        "lang_coverage": l_stats["coverage"],
        "lang_ece": l_stats["ece_known"],
        "lang_recall_known": l_stats["recall_known"],
        "api_p50_ms": round(float(np.percentile(proc_ms, 50)), 2),
        "api_p95_ms": round(float(np.percentile(proc_ms, 95)), 2),
        "http_p50_ms": round(float(np.percentile(http_ms, 50)), 2),
        "http_p95_ms": round(float(np.percentile(http_ms, 95)), 2),
    }


def _run_negative_edge_cases(client: TestClient) -> list[dict]:
    rng = np.random.default_rng(999)
    t_3s = np.linspace(0.0, 3.0, TARGET_SR * 3, endpoint=False, dtype=np.float32)

    def speech_burst(sec: float) -> np.ndarray:
        t = np.linspace(0.0, sec, max(16, int(TARGET_SR * sec)), endpoint=False, dtype=np.float32)
        return (0.2 * np.sin(2.0 * np.pi * 150.0 * t) + 0.1 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    cases: list[tuple[str, bytes, str, int]] = [
        ("silence_0.5s", _encode_wav(np.zeros(int(0.5 * TARGET_SR), dtype=np.float32)), "audio/wav", 200),
        ("silence_2.0s", _encode_wav(np.zeros(int(2.0 * TARGET_SR), dtype=np.float32)), "audio/wav", 200),
        ("silence_5.0s", _encode_wav(np.zeros(int(5.0 * TARGET_SR), dtype=np.float32)), "audio/wav", 200),
        ("short_0.10s", _encode_wav(speech_burst(0.10)), "audio/wav", 200),
        ("short_0.25s", _encode_wav(speech_burst(0.25)), "audio/wav", 200),
        ("short_0.40s", _encode_wav(speech_burst(0.40)), "audio/wav", 200),
        ("white_noise_3s", _encode_wav(rng.normal(0.0, 0.12, size=TARGET_SR * 3).astype(np.float32)), "audio/wav", 200),
        ("pink_noise_3s", _encode_wav(_pink_noise(TARGET_SR * 3, rng) * 0.12), "audio/wav", 200),
        ("low_freq_rumble_3s", _encode_wav((0.15 * np.sin(2.0 * np.pi * 35.0 * t_3s)).astype(np.float32)), "audio/wav", 200),
        ("pure_tone_440hz", _encode_wav((0.25 * np.sin(2.0 * np.pi * 440.0 * t_3s)).astype(np.float32)), "audio/wav", 200),
        ("pure_tone_1000hz", _encode_wav((0.25 * np.sin(2.0 * np.pi * 1000.0 * t_3s)).astype(np.float32)), "audio/wav", 200),
        ("dial_tone_350_440hz", _encode_wav((0.15 * np.sin(2.0 * np.pi * 350.0 * t_3s) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t_3s)).astype(np.float32)), "audio/wav", 200),
        ("severe_clip_square", _encode_wav(np.sign(np.sin(2.0 * np.pi * 140.0 * t_3s)).astype(np.float32)), "audio/wav", 200),
        ("severe_clip_overdrive", _encode_wav(np.clip(8.0 * speech_burst(3.0), -1.0, 1.0)), "audio/wav", 200),
        ("ultra_low_gain_neg90db", _encode_wav((1e-5 * speech_burst(3.0)).astype(np.float32)), "audio/wav", 200),
        ("nan_corrupt_header_text", b"NOT_AN_AUDIO_FILE_HEADER_1234567890", "audio/wav", 200),
        ("empty_payload", b"", "audio/wav", 200),
        ("truncated_riff_header", b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav", 200),
        ("random_binary_garbage", rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes(), "application/octet-stream", 200),
        ("oversized_payload_413", b"0" * 2048, "audio/wav", 413),
    ]
    assert len(cases) == 20

    results: list[dict] = []
    orig_max = analyze_module.MAX_UPLOAD_BYTES
    try:
        for name, payload, mime, expected_status in cases:
            if expected_status == 413:
                analyze_module.MAX_UPLOAD_BYTES = 1024
            else:
                analyze_module.MAX_UPLOAD_BYTES = orig_max

            t0 = time.perf_counter()
            res = client.post("/analyze", files={"audio": (f"{name}.bin", payload, mime)})
            http_ms = (time.perf_counter() - t0) * 1000.0
            body = res.json()

            if expected_status == 413:
                passed = res.status_code == 413
                results.append(
                    {
                        "case": name,
                        "expected_status": expected_status,
                        "actual_status": res.status_code,
                        "audio_quality": "n/a (413 rejected)",
                        "gender_pred": "n/a",
                        "language_pred": "n/a",
                        "processing_ms": round(http_ms, 2),
                        "passed": passed,
                    }
                )
            else:
                passed = (
                    res.status_code == 200
                    and body["audio_quality"] == "insufficient"
                    and body["gender"]["prediction"] == "unknown"
                    and body["language"]["prediction"] == "unknown"
                )
                results.append(
                    {
                        "case": name,
                        "expected_status": expected_status,
                        "actual_status": res.status_code,
                        "audio_quality": body["audio_quality"],
                        "gender_pred": body["gender"]["prediction"],
                        "language_pred": body["language"]["prediction"],
                        "processing_ms": body["processing_ms"],
                        "passed": passed,
                    }
                )
    finally:
        analyze_module.MAX_UPLOAD_BYTES = orig_max

    return results


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg binary is required for Opus condition")

    print("Loading 200 balanced Google FLEURS test samples (100 en_us + 100 hi_in)...")
    samples = _load_fleurs_test_samples()
    rng = np.random.default_rng(SEED)

    # Single FastAPI TestClient using the single app.state.predictor instance.
    client = TestClient(app)

    # Warmup once through HTTP
    _ = client.post("/analyze", files={"audio": ("warm.wav", _encode_wav(samples[0]["wave"]), "audio/wav")})

    conditions: list[tuple[str, callable]] = [
        ("clean", lambda w: (_encode_wav(w), "clean.wav", "audio/wav")),
        ("pink_noise_10db", lambda w: (_encode_wav(_add_noise_snr(w, 10.0, rng)), "noise10.wav", "audio/wav")),
        ("pink_noise_5db", lambda w: (_encode_wav(_add_noise_snr(w, 5.0, rng)), "noise5.wav", "audio/wav")),
        ("telephony_8khz", lambda w: (_encode_wav(_telephony_8khz(w)), "tel8k.wav", "audio/wav")),
        ("opus_16kbps", lambda w: (_encode_opus_bytes(w, ffmpeg_exe, "16k"), "opus.ogg", "audio/ogg")),
        ("chunk_2s", lambda w: (_encode_wav(select_active_window(w, TARGET_SR, max_seconds=2.0)), "c2s.wav", "audio/wav")),
        ("chunk_1s", lambda w: (_encode_wav(select_active_window(w, TARGET_SR, max_seconds=1.0)), "c1s.wav", "audio/wav")),
    ]

    summary_rows: list[dict] = []
    all_records: list[dict] = []

    for cond_name, encode_fn in conditions:
        print(f"Evaluating condition: {cond_name} (n={len(samples)})...")
        cond_records: list[dict] = []
        for s in samples:
            payload, fname, mime = encode_fn(s["wave"])
            t0 = time.perf_counter()
            res = client.post("/analyze", files={"audio": (fname, payload, mime)})
            http_ms = (time.perf_counter() - t0) * 1000.0
            assert res.status_code == 200
            body = res.json()

            rec = {
                "condition": cond_name,
                "lang_split": s["lang_split"],
                "filename": s["filename"],
                "true_gender": s["true_gender"],
                "gender_pred": body["gender"]["prediction"],
                "gender_conf": body["gender"]["confidence"],
                "true_lang": s["true_lang"],
                "language_pred": body["language"]["prediction"],
                "language_conf": body["language"]["confidence"],
                "audio_quality": body["audio_quality"],
                "processing_ms": body["processing_ms"],
                "http_ms": round(http_ms, 2),
            }
            cond_records.append(rec)
            all_records.append(rec)

        summary_rows.append(_summarize_condition(cond_name, "all_200", cond_records))
        if cond_name == "clean":
            summary_rows.append(
                _summarize_condition("clean", "en_us", [r for r in cond_records if r["lang_split"] == "en_us"])
            )
            summary_rows.append(
                _summarize_condition("clean", "hi_in", [r for r in cond_records if r["lang_split"] == "hi_in"])
            )

    print("Running 20 negative edge cases...")
    negative_results = _run_negative_edge_cases(client)
    neg_passed = sum(1 for r in negative_results if r["passed"])

    # Standardized 5.0s real-speech latency check (20 clips)
    lat_5s_wav = []
    lat_5s_webm = []
    for s in [x for x in samples if len(x["wave"]) >= 5 * TARGET_SR][:20]:
        clip = select_active_window(s["wave"], TARGET_SR, max_seconds=5.0)
        wav_b = _encode_wav(clip)
        t0 = time.perf_counter()
        assert client.post("/analyze", files={"audio": ("5s.wav", wav_b, "audio/wav")}).status_code == 200
        lat_5s_wav.append((time.perf_counter() - t0) * 1000.0)

        proc = subprocess.run(
            [
                ffmpeg_exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
                "-f", "wav", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1",
            ],
            input=wav_b,
            capture_output=True,
            timeout=10,
            check=True,
        )
        t1 = time.perf_counter()
        assert client.post("/analyze", files={"audio": ("5s.webm", proc.stdout, "audio/webm")}).status_code == 200
        lat_5s_webm.append((time.perf_counter() - t1) * 1000.0)

    report = {
        "dataset": {
            "name": "google/fleurs",
            "split": "test",
            "languages": ["en_us", "hi_in"],
            "n_samples": len(samples),
            "note": "FLEURS test split has disjoint speakers from dev (used for threshold tuning), though test.tsv itself lacks speaker_id.",
        },
        "latency_5s_real_speech": {
            "wav_p50_ms": round(float(np.percentile(lat_5s_wav, 50)), 2),
            "wav_p95_ms": round(float(np.percentile(lat_5s_wav, 95)), 2),
            "webm_opus_p50_ms": round(float(np.percentile(lat_5s_webm, 50)), 2),
            "webm_opus_p95_ms": round(float(np.percentile(lat_5s_webm, 95)), 2),
        },
        "conditions": summary_rows,
        "negative_edge_cases": {
            "total": len(negative_results),
            "passed": neg_passed,
            "cases": negative_results,
        },
    }

    (RESULTS_DIR / "eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Flatten nested dicts for clean CSV export
    csv_rows = []
    for row in summary_rows:
        flat = dict(row)
        flat["gender_recall_known"] = json.dumps(flat["gender_recall_known"])
        flat["lang_recall_known"] = json.dumps(flat["lang_recall_known"])
        csv_rows.append(flat)

    with open(RESULTS_DIR / "eval_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(RESULTS_DIR / "eval_negative_cases.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(negative_results[0].keys()))
        writer.writeheader()
        writer.writerows(negative_results)

    print("\n=== FLEURS test Summary ===")
    for r in summary_rows:
        print(
            f"{r['condition']:16s} ({r['scope']:7s}) | G_sel={r['gender_sel_acc']:.3f} G_f1={r['gender_sel_macro_f1']:.3f} "
            f"G_cov={r['gender_coverage']:.3f} G_ece={r['gender_ece']:.3f} | "
            f"L_sel={r['lang_sel_acc']:.3f} L_f1={r['lang_sel_macro_f1']:.3f} L_cov={r['lang_coverage']:.3f} L_ece={r['lang_ece']:.3f} | "
            f"api_p50={r['api_p50_ms']:.1f}ms api_p95={r['api_p95_ms']:.1f}ms"
        )
    print(f"\nNegative edge cases passed: {neg_passed}/{len(negative_results)}")
    print("5s real-speech latency:", report["latency_5s_real_speech"])


if __name__ == "__main__":
    main()
