"""Isolated validation & robustness benchmark for Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2.

Evaluates on 200 balanced Google FLEURS dev samples (100 en_us + 100 hi_in,
50 MALE + 50 FEMALE each) across clean, noisy, 8 kHz telephony, Opus-compressed,
and 1s/2s short-chunk conditions. Keeps all benchmark logic separate from `app/inference.py`.
"""
from __future__ import annotations

import csv
import io
import json
import math
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.helpers.decoder import TARGET_SR, find_ffmpeg, load_audio  # noqa: E402
from app.service.audio import assess_quality  # noqa: E402

MODEL_REPO = "Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2"
MODEL_FILENAME = "onnx/model_quantized.onnx"
ID2LABEL = {0: "male", 1: "female"}

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SEED = 42
SAMPLES_PER_LANG = 100  # 50 MALE + 50 FEMALE -> 200 total across en_us and hi_in
CALIBRATION_FRACTION = 0.30


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f pink noise via spectral shaping."""
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / TARGET_SR)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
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
    """Simulate narrowband PSTN/VoIP audio: 300-3400 Hz bandpass + 16k->8k->16k."""
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=TARGET_SR, output="sos")
    filtered = sosfiltfilt(sos, wave).astype(np.float32)
    down = resample_poly(filtered, 1, 2).astype(np.float32)
    up = resample_poly(down, 2, 1).astype(np.float32)
    if len(up) > len(wave):
        up = up[: len(wave)]
    elif len(up) < len(wave):
        up = np.pad(up, (0, len(wave) - len(up)))
    return up.astype(np.float32)


def _opus_compress(wave: np.ndarray, ffmpeg_exe: str, bitrate: str = "16k") -> np.ndarray:
    """Round-trip through Ogg/Opus at 16 kbps in memory (zero disk writes)."""
    buf = io.BytesIO()
    sf.write(buf, wave, TARGET_SR, format="WAV", subtype="PCM_16")
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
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
        input=buf.getvalue(),
        capture_output=True,
        timeout=10,
        check=True,
    )
    decoded, _ = load_audio(proc.stdout, target_sr=TARGET_SR)
    return decoded


def _crop_active_chunk(wave: np.ndarray, seconds: float) -> np.ndarray:
    target_len = int(round(seconds * TARGET_SR))
    if len(wave) <= target_len:
        return wave
    # Choose the window with highest RMS energy so short chunks contain speech.
    hop = max(1, int(0.05 * TARGET_SR))
    best_start = 0
    best_energy = -1.0
    for start in range(0, len(wave) - target_len + 1, hop):
        seg = wave[start : start + target_len]
        energy = float(np.mean(seg.astype(np.float64) ** 2))
        if energy > best_energy:
            best_energy = energy
            best_start = start
    return wave[best_start : best_start + target_len].copy()


def _expected_calibration_error(y_true: np.ndarray, probs_correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs_correct >= lo) & (probs_correct <= hi)
        else:
            mask = (probs_correct >= lo) & (probs_correct < hi)
        if np.any(mask):
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(probs_correct[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def _load_fleurs_dev_samples() -> list[dict]:
    """Download en_us + hi_in dev metadata & tarballs and select 200 balanced clips."""
    rng = np.random.default_rng(SEED)
    selected: list[dict] = []

    for lang in ("en_us", "hi_in"):
        tsv_path = hf_hub_download("google/fleurs", f"data/{lang}/dev.tsv", repo_type="dataset")
        tar_path = hf_hub_download("google/fleurs", f"data/{lang}/audio/dev.tar.gz", repo_type="dataset")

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
                # Keep utterances >= 2.2s so 1s/2s chunk robustness tests are well-defined.
                if num_samples < int(2.2 * TARGET_SR):
                    continue
                by_gender[raw_gender.lower()].append(
                    {
                        "lang": lang,
                        "sentence_id": sentence_id,
                        "filename": filename,
                        "gender": raw_gender.lower(),
                    }
                )

        per_class = SAMPLES_PER_LANG // 2
        chosen_for_lang: list[dict] = []
        for g in ("male", "female"):
            pool = by_gender[g]
            if len(pool) < per_class:
                raise RuntimeError(f"Insufficient {lang} {g} samples: {len(pool)} < {per_class}")
            idx = rng.choice(len(pool), size=per_class, replace=False)
            for i in idx:
                chosen_for_lang.append(pool[int(i)])

        # Partition into calibration (~30%) and held-out eval (~70%) grouped by sentence_id.
        # Note: FLEURS dev lacks speaker_id; grouping by sentence_id prevents prompt overlap.
        prompt_groups: dict[str, list[dict]] = defaultdict(list)
        for item in chosen_for_lang:
            prompt_groups[item["sentence_id"]].append(item)

        group_keys = list(prompt_groups.keys())
        rng.shuffle(group_keys)
        cal_target = int(round(len(chosen_for_lang) * CALIBRATION_FRACTION))
        cal_count = 0
        for k in group_keys:
            split = "calibration" if cal_count < cal_target else "eval"
            for item in prompt_groups[k]:
                item["split"] = split
                selected.append(item)
            if split == "calibration":
                cal_count += len(prompt_groups[k])

        wanted_names = {item["filename"]: item for item in selected if item["lang"] == lang}
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                basename = Path(member.name).name
                if basename in wanted_names:
                    raw_bytes = tf.extractfile(member).read()
                    wave, sr = load_audio(raw_bytes, target_sr=TARGET_SR)
                    wanted_names[basename]["wave"] = wave
                    wanted_names[basename]["sr"] = sr

    missing = [s["filename"] for s in selected if "wave" not in s]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} extracted FLEURS clips: {missing[:5]}")
    return selected


def _compute_metrics(records: list[dict], threshold: float | None = None) -> dict:
    y_true = [r["true_gender"] for r in records]
    y_pred = [r["pred_gender"] for r in records]
    conf = np.array([r["confidence"] for r in records], dtype=np.float64)
    lat = np.array([r["latency_ms"] for r in records], dtype=np.float64)

    correct_flags = np.array([1.0 if yt == yp else 0.0 for yt, yp in zip(y_true, y_pred)], dtype=np.float64)
    brier = float(np.mean((conf - correct_flags) ** 2)) if len(records) else 0.0
    ece = _expected_calibration_error(correct_flags, conf)

    metrics = {
        "n": len(records),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=["male", "female"], average="macro")), 4),
        "recall_male": round(float(recall_score(y_true, y_pred, labels=["male"], average=None)[0]), 4),
        "recall_female": round(float(recall_score(y_true, y_pred, labels=["female"], average=None)[0]), 4),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "mean_confidence": round(float(np.mean(conf)), 4),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "quality_good_pct": round(float(np.mean([r["quality"] == "good" for r in records])), 4),
        "quality_degraded_pct": round(float(np.mean([r["quality"] == "degraded" for r in records])), 4),
        "quality_insufficient_pct": round(float(np.mean([r["quality"] == "insufficient" for r in records])), 4),
    }

    if threshold is not None:
        accepted = [r for r in records if r["confidence"] >= threshold]
        coverage = len(accepted) / len(records) if records else 0.0
        sel_acc = (
            float(accuracy_score([r["true_gender"] for r in accepted], [r["pred_gender"] for r in accepted]))
            if accepted
            else 0.0
        )
        metrics["threshold"] = round(threshold, 2)
        metrics["selective_coverage"] = round(coverage, 4)
        metrics["selective_accuracy"] = round(sel_acc, 4)
    return metrics


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg binary is required for Opus robustness evaluation")

    print(f"Loading model: {MODEL_REPO} ({MODEL_FILENAME})...")
    t_load0 = time.perf_counter()
    model_path = Path(hf_hub_download(MODEL_REPO, MODEL_FILENAME))
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    sess_opts = ort.SessionOptions()
    sess_opts.inter_op_num_threads = 1
    sess_opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    # Warmup pass (1s audio)
    _ = sess.run(None, {input_name: np.zeros((1, TARGET_SR), dtype=np.float32)})
    load_time_ms = (time.perf_counter() - t_load0) * 1000.0
    print(f"Loaded in {load_time_ms:.1f} ms | Size: {model_size_mb:.2f} MB")

    # Standardized 5.0-second CPU latency benchmark
    rng = np.random.default_rng(SEED)
    dummy_5s = (rng.normal(0.0, 0.05, size=(1, TARGET_SR * 5))).astype(np.float32)
    lat_5s = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: dummy_5s})
        lat_5s.append((time.perf_counter() - t0) * 1000.0)
    p50_5s = float(np.percentile(lat_5s, 50))
    p95_5s = float(np.percentile(lat_5s, 95))
    print(f"Standardized 5s CPU inference latency: p50={p50_5s:.2f} ms, p95={p95_5s:.2f} ms")

    print("Loading 200 balanced Google FLEURS dev samples (100 en_us + 100 hi_in)...")
    samples = _load_fleurs_dev_samples()
    cal_count = sum(1 for s in samples if s["split"] == "calibration")
    eval_count = sum(1 for s in samples if s["split"] == "eval")
    print(f"Selected {len(samples)} samples (calibration={cal_count}, held-out eval={eval_count})")

    def infer(wave: np.ndarray) -> tuple[str, float, float]:
        inp = np.asarray(wave, dtype=np.float32)[None, :]
        t0 = time.perf_counter()
        logits = sess.run(None, {input_name: inp})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return ID2LABEL[idx], float(probs[idx]), ms

    # 1) Evaluate all 200 samples on clean audio
    clean_records: list[dict] = []
    for s in samples:
        quality = assess_quality(s["wave"], TARGET_SR)
        pred, conf, lat_ms = infer(s["wave"])
        clean_records.append(
            {
                "lang": s["lang"],
                "filename": s["filename"],
                "split": s["split"],
                "true_gender": s["gender"],
                "pred_gender": pred,
                "confidence": conf,
                "latency_ms": lat_ms,
                "quality": quality,
                "duration_s": round(len(s["wave"]) / TARGET_SR, 3),
            }
        )

    # Tune confidence threshold on calibration split only
    cal_records = [r for r in clean_records if r["split"] == "calibration"]
    eval_clean_records = [r for r in clean_records if r["split"] == "eval"]

    threshold_sweep = []
    for tau in np.round(np.arange(0.50, 0.96, 0.05), 2):
        accepted = [r for r in cal_records if r["confidence"] >= tau]
        cov = len(accepted) / len(cal_records) if cal_records else 0.0
        acc = (
            float(accuracy_score([r["true_gender"] for r in accepted], [r["pred_gender"] for r in accepted]))
            if accepted
            else 0.0
        )
        threshold_sweep.append({"threshold": float(tau), "coverage": round(cov, 4), "accuracy": round(acc, 4)})

    # Choose highest threshold keeping calibration coverage >= 0.90 (or best selective accuracy).
    eligible = [t for t in threshold_sweep if t["coverage"] >= 0.90]
    chosen_tau = max(eligible, key=lambda x: (x["accuracy"], x["threshold"]))["threshold"] if eligible else 0.65

    # 2) Robustness checks on the held-out eval split (140 samples)
    eval_samples = [s for s in samples if s["split"] == "eval"]
    conditions: list[tuple[str, callable]] = [
        ("clean", lambda w: w),
        ("pink_noise_10db", lambda w: _add_noise_snr(w, 10.0, rng)),
        ("pink_noise_5db", lambda w: _add_noise_snr(w, 5.0, rng)),
        ("telephony_8khz", _telephony_8khz),
        ("opus_16kbps", lambda w: _opus_compress(w, ffmpeg_exe, "16k")),
        ("chunk_2s", lambda w: _crop_active_chunk(w, 2.0)),
        ("chunk_1s", lambda w: _crop_active_chunk(w, 1.0)),
    ]

    robustness_summary: list[dict] = []
    all_condition_records: list[dict] = []
    for cond_name, transform in conditions:
        cond_records: list[dict] = []
        for s in eval_samples:
            transformed = transform(s["wave"])
            quality = assess_quality(transformed, TARGET_SR)
            pred, conf, lat_ms = infer(transformed)
            rec = {
                "condition": cond_name,
                "lang": s["lang"],
                "filename": s["filename"],
                "true_gender": s["gender"],
                "pred_gender": pred,
                "confidence": conf,
                "latency_ms": lat_ms,
                "quality": quality,
            }
            cond_records.append(rec)
            all_condition_records.append(rec)
        summary_row = {"condition": cond_name, "scope": "held_out_all"}
        summary_row.update(_compute_metrics(cond_records, threshold=chosen_tau))
        robustness_summary.append(summary_row)

    # Language breakdown on all 200 clean samples + held-out clean
    clean_breakdowns = {
        "clean_all_200": _compute_metrics(clean_records, threshold=chosen_tau),
        "clean_en_us_100": _compute_metrics([r for r in clean_records if r["lang"] == "en_us"], threshold=chosen_tau),
        "clean_hi_in_100": _compute_metrics([r for r in clean_records if r["lang"] == "hi_in"], threshold=chosen_tau),
        "clean_calibration": _compute_metrics(cal_records, threshold=chosen_tau),
        "clean_held_out": _compute_metrics(eval_clean_records, threshold=chosen_tau),
    }

    report = {
        "model": {
            "repo": MODEL_REPO,
            "file": MODEL_FILENAME,
            "license": "MIT",
            "size_mb": round(model_size_mb, 2),
            "load_time_ms": round(load_time_ms, 2),
            "standardized_5s_cpu_p50_ms": round(p50_5s, 2),
            "standardized_5s_cpu_p95_ms": round(p95_5s, 2),
        },
        "dataset": {
            "name": "google/fleurs",
            "split": "dev",
            "languages": ["en_us", "hi_in"],
            "total_samples": len(samples),
            "calibration_samples": cal_count,
            "held_out_samples": eval_count,
            "speaker_separation_note": (
                "FLEURS dev does not include speaker_id; calibration/eval splits were "
                "grouped by sentence_id so prompts do not overlap."
            ),
        },
        "threshold_tuning": {
            "chosen_threshold": chosen_tau,
            "calibration_sweep": threshold_sweep,
        },
        "clean_breakdowns": clean_breakdowns,
        "robustness_held_out": robustness_summary,
    }

    json_path = RESULTS_DIR / "ecapa_fleurs_validation.json"
    csv_path = RESULTS_DIR / "ecapa_fleurs_robustness.csv"
    preds_path = RESULTS_DIR / "ecapa_fleurs_predictions.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_rows = []
    for name, metrics in clean_breakdowns.items():
        csv_rows.append({"condition": "clean", "scope": name, **metrics})
    csv_rows.extend(robustness_summary)

    fieldnames = list(csv_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(preds_path, "w", newline="", encoding="utf-8") as fh:
        p_fields = list(all_condition_records[0].keys())
        writer = csv.DictWriter(fh, fieldnames=p_fields)
        writer.writeheader()
        writer.writerows(all_condition_records)

    print("\n=== Clean Validation (200 Balanced FLEURS dev samples) ===")
    for k, m in clean_breakdowns.items():
        print(
            f"{k:18s} | n={m['n']:3d} | acc={m['accuracy']:.4f} | f1={m['macro_f1']:.4f} | "
            f"rec(M/F)={m['recall_male']:.3f}/{m['recall_female']:.3f} | ece={m['ece']:.4f} | "
            f"sel@{chosen_tau:.2f}={m['selective_accuracy']:.4f} (cov={m['selective_coverage']:.3f}) | "
            f"p50={m['latency_p50_ms']:.1f}ms p95={m['latency_p95_ms']:.1f}ms"
        )

    print("\n=== Held-Out Robustness Summary ===")
    for m in robustness_summary:
        print(
            f"{m['condition']:16s} | n={m['n']:3d} | acc={m['accuracy']:.4f} | f1={m['macro_f1']:.4f} | "
            f"rec(M/F)={m['recall_male']:.3f}/{m['recall_female']:.3f} | ece={m['ece']:.4f} | "
            f"sel@{chosen_tau:.2f}={m['selective_accuracy']:.4f} (cov={m['selective_coverage']:.3f}) | "
            f"qual(G/D/I)={m['quality_good_pct']:.2f}/{m['quality_degraded_pct']:.2f}/{m['quality_insufficient_pct']:.2f} | "
            f"p50={m['latency_p50_ms']:.1f}ms p95={m['latency_p95_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
