"""Isolated benchmark for christopherthompson81/voxlingua107-lid-onnx (FP32 vs INT8).

Evaluates license, preprocessing, CPU latency (5.0s, 2.5s, 2.0s, 1.0s), and
language identification accuracy on 200 Google FLEURS dev samples (100 en_us +
100 hi_in, split 60 calibration / 140 held-out grouped by sentence_id).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.settings import TARGET_SR  # noqa: E402
from app.helpers.signal import select_active_window  # noqa: E402
from app.scripts.benchmark_gender_models import (  # noqa: E402
    _expected_calibration_error,
    _load_fleurs_dev_samples,
    _softmax,
)

LID_REPO = "christopherthompson81/voxlingua107-lid-onnx"
LID_MODEL_FILE = "voxlingua107.onnx"
LID_LANG_MAP_FILE = "lang_map.json"
SEED = 42


def _make_session(model_path: Path, threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "1")
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _benchmark_latency(sess: ort.InferenceSession, seconds: float, runs: int = 20) -> dict[str, float]:
    inp_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(SEED)
    x = rng.normal(0.0, 0.05, size=(1, int(round(seconds * TARGET_SR)))).astype(np.float32)
    for _ in range(3):
        sess.run(None, {inp_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def _evaluate_variant(
    name: str,
    sess: ort.InferenceSession,
    id2iso: dict[int, str],
    samples: list[dict],
) -> dict:
    inp_name = sess.get_inputs()[0].name

    def infer(wave: np.ndarray) -> tuple[str, float, float]:
        t0 = time.perf_counter()
        outputs = sess.run(None, {inp_name: wave[None, :]})
        ms = (time.perf_counter() - t0) * 1000.0
        logits = outputs[0][0]
        probs = _softmax(logits)
        idx = int(np.argmax(probs))
        return id2iso[idx], float(probs[idx]), ms

    latency_bench = {
        "5.0s": _benchmark_latency(sess, 5.0),
        "2.5s": _benchmark_latency(sess, 2.5),
        "2.0s": _benchmark_latency(sess, 2.0),
        "1.0s": _benchmark_latency(sess, 1.0),
    }

    windows: list[tuple[str, float | None]] = [
        ("cap_5.0s", 5.0),
        ("win_2.5s", 2.5),
        ("win_2.0s", 2.0),
        ("win_1.0s", 1.0),
    ]

    window_results: dict[str, dict] = {}
    chosen_tau = 0.50

    for win_name, max_s in windows:
        records = []
        for s in samples:
            true_iso = "en" if s["lang"] == "en_us" else "hi"
            chunk = select_active_window(s["wave"], TARGET_SR, max_seconds=max_s) if max_s else s["wave"]
            pred_iso, conf, lat_ms = infer(chunk)
            records.append(
                {
                    "lang": s["lang"],
                    "split": s["split"],
                    "true_iso": true_iso,
                    "pred_iso": pred_iso,
                    "confidence": conf,
                    "latency_ms": lat_ms,
                }
            )

        cal = [r for r in records if r["split"] == "calibration"]
        evl = [r for r in records if r["split"] == "eval"]

        if win_name == "cap_5.0s":
            sweep = []
            for tau in np.round(np.arange(0.30, 0.91, 0.05), 2):
                acc_recs = [r for r in cal if r["confidence"] >= tau]
                cov = len(acc_recs) / len(cal) if cal else 0.0
                acc = (
                    float(accuracy_score([r["true_iso"] for r in acc_recs], [r["pred_iso"] for r in acc_recs]))
                    if acc_recs
                    else 0.0
                )
                sweep.append({"threshold": float(tau), "coverage": round(cov, 4), "accuracy": round(acc, 4)})
            eligible = [t for t in sweep if t["coverage"] >= 0.85]
            chosen_tau = max(eligible, key=lambda x: (x["accuracy"], x["threshold"]))["threshold"] if eligible else 0.50

        def summarize(subset: list[dict]) -> dict:
            y_true = [r["true_iso"] for r in subset]
            y_pred = [r["pred_iso"] for r in subset]
            conf = np.array([r["confidence"] for r in subset], dtype=np.float64)
            lat = np.array([r["latency_ms"] for r in subset], dtype=np.float64)
            correct = np.array([1.0 if a == b else 0.0 for a, b in zip(y_true, y_pred)], dtype=np.float64)

            en_sub = [r for r in subset if r["true_iso"] == "en"]
            hi_sub = [r for r in subset if r["true_iso"] == "hi"]
            en_acc = float(np.mean([r["pred_iso"] == "en" for r in en_sub])) if en_sub else 0.0
            hi_acc = float(np.mean([r["pred_iso"] == "hi" for r in hi_sub])) if hi_sub else 0.0

            accepted = [r for r in subset if r["confidence"] >= chosen_tau]
            sel_cov = len(accepted) / len(subset) if subset else 0.0
            sel_acc = (
                float(np.mean([r["pred_iso"] == r["true_iso"] for r in accepted]))
                if accepted
                else 0.0
            )
            return {
                "n": len(subset),
                "accuracy": round(float(np.mean(correct)), 4),
                "recall_en": round(en_acc, 4),
                "recall_hi": round(hi_acc, 4),
                "ece": round(_expected_calibration_error(correct, conf), 4),
                "mean_confidence": round(float(np.mean(conf)), 4),
                f"selective_acc@{chosen_tau:.2f}": round(sel_acc, 4),
                f"selective_cov@{chosen_tau:.2f}": round(sel_cov, 4),
                "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
                "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
            }

        window_results[win_name] = {
            "all_200": summarize(records),
            "held_out_140": summarize(evl),
        }

    return {
        "variant": name,
        "latency_standardized": latency_bench,
        "chosen_threshold": chosen_tau,
        "windows": window_results,
    }


def main() -> None:
    print(f"Downloading {LID_REPO}...")
    t0 = time.perf_counter()
    fp32_path = Path(hf_hub_download(LID_REPO, LID_MODEL_FILE))
    lang_map_path = Path(hf_hub_download(LID_REPO, LID_MODEL_FILE.replace(LID_MODEL_FILE, LID_LANG_MAP_FILE)))
    fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)

    lang_map = json.loads(lang_map_path.read_text(encoding="utf-8"))
    # lang_map maps str(idx) -> {"iso": ..., "name": ...} or list; support both.
    if isinstance(lang_map, dict):
        id2iso = {
            int(k): (v["iso"] if isinstance(v, dict) else str(v))
            for k, v in lang_map.items()
        }
    else:
        id2iso = {i: (v["iso"] if isinstance(v, dict) else str(v)) for i, v in enumerate(lang_map)}

    t_sess0 = time.perf_counter()
    fp32_sess = _make_session(fp32_path, threads=2)
    _ = fp32_sess.run(None, {fp32_sess.get_inputs()[0].name: np.zeros((1, TARGET_SR), dtype=np.float32)})
    fp32_load_ms = (time.perf_counter() - t_sess0) * 1000.0
    print(f"FP32 loaded in {fp32_load_ms:.1f} ms | Size: {fp32_size_mb:.2f} MB | Classes: {len(id2iso)}")
    print("Inputs:", [(i.name, i.shape, i.type) for i in fp32_sess.get_inputs()])
    print("Outputs:", [(o.name, o.shape, o.type) for o in fp32_sess.get_outputs()])

    print("Loading 200 balanced FLEURS dev samples (100 en_us + 100 hi_in)...")
    samples = _load_fleurs_dev_samples()

    fp32_res = _evaluate_variant("fp32", fp32_sess, id2iso, samples)
    fp32_res["size_mb"] = round(fp32_size_mb, 2)
    fp32_res["load_time_ms"] = round(fp32_load_ms, 2)

    int8_res: dict
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            int8_path = Path(tmpdir) / "voxlingua107_int8.onnx"
            # Exclude the 2 frontend cosine/sine DFT Conv1D nodes; quantize ECAPA Conv/MatMul/Gemm to QUInt8.
            model_proto = onnx.load(str(fp32_path))
            dft_convs = [n.name for n in model_proto.graph.node if n.op_type == "Conv"][:2]
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
                nodes_to_exclude=dft_convs,
            )
            int8_size_mb = int8_path.stat().st_size / (1024 * 1024)
            t_i0 = time.perf_counter()
            int8_sess = _make_session(int8_path, threads=2)
            _ = int8_sess.run(None, {int8_sess.get_inputs()[0].name: np.zeros((1, TARGET_SR), dtype=np.float32)})
            int8_load_ms = (time.perf_counter() - t_i0) * 1000.0
            int8_res = _evaluate_variant("int8_dynamic_ecapa", int8_sess, id2iso, samples)
            int8_res["size_mb"] = round(int8_size_mb, 2)
            int8_res["load_time_ms"] = round(int8_load_ms, 2)
            int8_res["excluded_dft_nodes"] = dft_convs
    except Exception as exc:
        int8_res = {"variant": "int8_dynamic_ecapa", "error": f"{type(exc).__name__}: {exc}"}

    summary = {
        "repo": LID_REPO,
        "license": "Apache-2.0",
        "variants": [fp32_res, int8_res],
    }

    out_path = Path(__file__).resolve().parents[1] / "results" / "voxlingua107_fleurs_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
