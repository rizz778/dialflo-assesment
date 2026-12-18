# Evaluation Card — Caller Attribute Inference Pipeline

## 1. Scope & Methodology
- **Evaluated System:** Production `POST /analyze` FastAPI endpoint (`app.main:app`, single `app.state.predictor` instance; zero duplicate inference or extra model sessions).
- **Models Evaluated Together:**
  - **Gender (primary):** `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2` (ECAPA-TDNN INT8 ONNX, MIT, `15.31 MB`, max `5.0 s` active speech window, temperature `1.4`, `unknown` threshold `0.65`).
  - **Language (secondary):** `christopherthompson81/voxlingua107-lid-onnx` (ECAPA-TDNN dynamic INT8 excluding the 2 frontend DFT Conv1D layers, Apache-2.0, `21.97 MB`, max `3.0 s` active speech sub-window, temperature `1.1`, `unknown` threshold `0.65`).
  - **Age Bracket:** Intentionally left at `"unknown"` (`0.0`) after model evaluation (see Limitations).
- **Dataset:** Google FLEURS `test` split (`en_us` and `hi_in`, `n = 200` balanced clips: `50 MALE + 50 FEMALE` per language, utterances `>= 2.2 s`). Threshold tuning and prior sanity checks used FLEURS `dev` (`dev` and `test` have disjoint speakers in FLEURS).
- **Reproduce:**
  ```bash
  python benchmarks/eval_pipeline.py
  ```
  Outputs: `benchmarks/results/eval_summary.json`, `benchmarks/results/eval_summary.csv`, `benchmarks/results/eval_negative_cases.csv`.

---

## 2. Held-Out Accuracy, Calibration & Latency (FLEURS `test`, `n = 200`)

### Clean Speech Breakdown
| Scope | `n` | `audio_quality` (G / D / I) | Gender Sel. Acc (Cov) | Gender E2E Acc | Gender Macro-F1 | Gender ECE | Lang Sel. Acc (Cov) | Lang E2E Acc | Lang Macro-F1 | Lang ECE | API `p50` / `p95` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **All (`en_us` + `hi_in`)** | 200 | `67.5% / 30.0% / 2.5%` | **0.9794** (`0.970`) | 0.9500 | 0.9794 | 0.0764 | **0.9325** (`0.815`) | 0.7600 | 0.9632 | 0.0879 | `222.5 / 261.1 ms` |
| **`en_us`** | 100 | `50.0% / 50.0% / 0.0%` | **1.0000** (`1.000`) | 1.0000 | 1.0000 | 0.1220 | **0.9659** (`0.880`) | 0.8500 | 0.9827 | 0.1077 | `219.0 / 251.0 ms` |
| **`hi_in`** | 100 | `85.0% / 10.0% / 5.0%` | **0.9574** (`0.940`) | 0.9000 | 0.9574 | 0.0279 | **0.8933** (`0.750`) | 0.6700 | 0.9437 | 0.1108 | `225.0 / 272.7 ms` |

### Acoustic & Duration Stress Conditions (`n = 200` per condition)
| Condition | `audio_quality` (G / D / I) | Gender Sel. Acc (Cov) | Gender E2E Acc | Gender Macro-F1 | Gender ECE | Lang Sel. Acc (Cov) | Lang E2E Acc | Lang Macro-F1 | Lang ECE | API `p50` / `p95` |
|---|---|---|---|---|---|---|---|---|---|---|
| `clean` | `67.5% / 30.0% / 2.5%` | 0.9794 (`0.970`) | 0.9500 | 0.9794 | 0.0764 | 0.9325 (`0.815`) | 0.7600 | 0.9632 | 0.0879 | `222.5 / 261.1 ms` |
| `pink_noise_10db` | `5.0% / 90.5% / 4.5%` | 0.9843 (`0.955`) | 0.9400 | 0.9843 | 0.1713 | 0.9360 (`0.625`) | 0.5850 | 0.9652 | 0.1288 | `227.0 / 271.1 ms` |
| `pink_noise_5db` | `0.0% / 86.0% / 14.0%` | 0.9942 (`0.855`) | 0.8500 | 0.9941 | 0.1885 | 0.8900 (`0.500`) | 0.4450 | 0.9397 | 0.1022 | `227.0 / 260.3 ms` |
| `telephony_8khz` | `90.0% / 10.0% / 0.0%` | 0.9800 (`1.000`) | 0.9800 | 0.9800 | 0.0653 | 0.8581 (`0.740`) | 0.6350 | 0.9134 | 0.0966 | `235.0 / 276.3 ms` |
| `opus_16kbps` | `69.0% / 29.5% / 1.5%` | 0.9796 (`0.980`) | 0.9600 | 0.9796 | 0.0807 | 0.9250 (`0.800`) | 0.7400 | 0.9601 | 0.0769 | `210.0 / 264.1 ms` |
| `chunk_2s` | `56.0% / 39.0% / 5.0%` | 0.9785 (`0.930`) | 0.9100 | 0.9785 | 0.0928 | 0.8676 (`0.680`) | 0.5900 | 0.9240 | 0.0604 | `127.0 / 148.1 ms` |
| `chunk_1s` | `0.0% / 94.0% / 6.0%` | 0.9831 (`0.890`) | 0.8750 | 0.9831 | 0.1800 | 0.7391 (`0.115`) | 0.0850 | 0.7745 | 0.0805 | `70.0 / 88.2 ms` |

* **Standardized 5.0-second Real Speech HTTP Latency (`n = 20`):**
  * **WAV (16 kHz PCM16):** `p50 = 236.04 ms`, `p95 = 353.10 ms`
  * **WebM/Opus:** `p50 = 269.82 ms`, `p95 = 339.31 ms`

---

## 3. Negative Edge-Case Suite (`20 / 20 Passed`)
Tested through `POST /analyze` (`benchmarks/results/eval_negative_cases.csv`):
- **Silence** (`0.5s`, `2.0s`, `5.0s` WAV): `200`, `insufficient`, `unknown` (`0.0`).
- **Too-short bursts** (`0.10s`, `0.25s`, `0.40s` WAV): `200`, `insufficient`, `unknown` (`0.0`).
- **Pure noise / rumble** (white noise, pink noise, `35 Hz` rumble): `200`, `insufficient`, `unknown` (`0.0`).
- **Stationary single & dual tones** (`440 Hz`, `1000 Hz`, `350+440 Hz` dial tone): `200`, `insufficient`, `unknown` (`0.0`).
- **Severe clipping & near-zero gain** (square wave, `8x` clipped speech, `-90 dBFS` signal): `200`, `insufficient`, `unknown` (`0.0`).
- **Corrupt / empty / binary garbage** (`""`, bad text header, truncated RIFF, random bytes): `200`, `insufficient`, `unknown` (`0.0`).
- **Oversized upload** (`> MAX_UPLOAD_BYTES`): `413 Content Too Large`.

---

## 4. Honest Limitations & Known Risks
1. **No `speaker_id` in FLEURS `test.tsv`:** While FLEURS `dev` and `test` have disjoint speakers, `test.tsv` lacks `speaker_id`, so multiple utterances inside the 200-clip `test` sample can share anonymous speakers.
2. **Language coverage vs. selective accuracy trade-off:** VoxLingua107 classifies across 107 languages, so applying the `0.65` confidence threshold + `degraded` scaling abstains (`unknown`) on `18.5%` of clean clips (`25.0%` on `hi_in`), `37.5%` at `10 dB` noise, and `88.5%` on `1.0s` chunks—keeping selective accuracy high (`93.3%` clean, `93.6%` at `10 dB`) at the expense of lower end-to-end coverage (`76.0%` clean, `58.5%` at `10 dB`, `8.5%` on `1.0s` clips).
3. **Hindi male recall & Indo-Aryan confusion:** On clean `hi_in`, gender selective male recall is `0.9184` (vs `1.0000` female; `5%` of `hi_in` clips were flagged `insufficient`), and Hindi language misclassifications skew toward closely related Indo-Aryan languages (`gu`, `ur`, `pa`) or narrowband `8 kHz` telephony (`hi` selective recall `0.7143`).
4. **Under-confidence on `en_us` / noisy degraded audio (`ECE = 0.12–0.19`):** The `0.85x` `degraded` penalty is intentionally conservative, pushing confidence below empirical accuracy (`~98–99%` selective accuracy at `~0.81` reported confidence).
5. **Age bracket not implemented (`unknown`):** Public pretrained speaker-age models inspected (`audeering/wav2vec2-large-robust-*`, `Cis-Labs/wav2vec2-large-robust-24-age-gender`, `empiriolabsai/speaker-age`, `versae/wav2vec2-base-finetuned-coscan-age_group`, `griko/age_reg_ann_ecapa_timit`) fail commercial licensing, `18-30 / 31-45 / 46-60 / 60+` bracket alignment, calibration, or the remaining `~225 ms` p95 CPU latency budget.
6. **Hardware / Environment Scope:** Latency numbers above were measured on the local Windows CPU host (`TestClient`, Python 3.13); Linux Docker container CPU latency has not yet been measured.
