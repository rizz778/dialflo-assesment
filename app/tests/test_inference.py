"""Unit tests for independent gender + language inference, windowing, and calibration."""
from __future__ import annotations

import time

import numpy as np
import pytest

from app.core.settings import TARGET_SR
from app.helpers.signal import (
    apply_quality_calibration,
    calibrated_softmax,
    select_active_window,
)
from app.main import predictor as shared_predictor
from app.service.inference import Predictor
from app.tests.test_audio import _make_speech_like_wave


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return shared_predictor


def test_select_active_window_picks_highest_energy_segment():
    # 12s wave where speech is concentrated between 7s and 11s
    wave = np.zeros(TARGET_SR * 12, dtype=np.float32)
    wave[TARGET_SR * 7 : TARGET_SR * 11] = 0.25
    window = select_active_window(wave, TARGET_SR, max_seconds=5.0)
    assert len(window) == TARGET_SR * 5
    assert float(np.sqrt(np.mean(window**2))) > 0.15


def test_calibrated_softmax_softens_overconfident_logits():
    logits = np.array([4.0, 0.0], dtype=np.float32)
    raw = calibrated_softmax(logits, temperature=1.0)
    soft = calibrated_softmax(logits, temperature=1.5)
    assert raw[0] > soft[0] > 0.5
    assert np.isclose(np.sum(soft), 1.0)


def test_apply_quality_calibration_gates_insufficient_and_degraded():
    assert apply_quality_calibration("male", 0.99, "insufficient") == ("unknown", 0.0)

    label_deg, conf_deg = apply_quality_calibration("female", 0.98, "degraded", unknown_threshold=0.65)
    assert label_deg == "female"
    assert conf_deg <= 0.88

    label_unk, conf_unk = apply_quality_calibration("male", 0.70, "degraded", unknown_threshold=0.65)
    assert label_unk == "unknown"
    assert conf_unk < 0.65


def test_predictor_contract_and_insufficient_gating(predictor: Predictor):
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    out_insuff = predictor.predict(silence, TARGET_SR, quality="insufficient")
    assert out_insuff["gender"].prediction == "unknown"
    assert out_insuff["gender"].confidence == 0.0
    assert out_insuff["language"].prediction == "unknown"
    assert out_insuff["language"].confidence == 0.0
    assert out_insuff["age_bracket"].prediction == "unknown"

    speech = _make_speech_like_wave(duration_s=3.0, f0=120.0)
    out_good = predictor.predict(speech, TARGET_SR, quality="good")
    assert out_good["gender"].prediction in {"male", "female", "unknown"}
    assert 0.0 <= out_good["gender"].confidence <= 1.0
    assert isinstance(out_good["language"].prediction, str)
    assert 0.0 <= out_good["language"].confidence <= 1.0
    assert out_good["age_bracket"].prediction == "unknown"


def test_gender_remains_independent_when_language_disabled():
    gender_only = Predictor(enable_language=False)
    speech = _make_speech_like_wave(duration_s=3.0, f0=120.0)
    out = gender_only.predict(speech, TARGET_SR, quality="good")
    assert out["gender"].prediction in {"male", "female", "unknown"}
    assert out["language"].prediction == "unknown"
    assert out["language"].confidence == 0.0


def test_language_gates_very_short_clips(predictor: Predictor):
    short_speech = _make_speech_like_wave(duration_s=0.6, f0=140.0, pauses=False)
    lang = predictor.predict_language(short_speech, TARGET_SR, quality="degraded")
    assert lang.prediction == "unknown"
    assert lang.confidence == 0.0


def test_predictor_5s_cpu_latency_under_budget(predictor: Predictor):
    wave_5s = _make_speech_like_wave(duration_s=5.0, f0=180.0)
    gender_times = []
    combined_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = predictor.predict_gender(wave_5s, TARGET_SR, quality="good")
        gender_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = predictor.predict(wave_5s, TARGET_SR, quality="good")
        combined_times.append((time.perf_counter() - t1) * 1000.0)

    assert float(np.median(gender_times)) < 250.0
    assert float(np.median(combined_times)) < 380.0
