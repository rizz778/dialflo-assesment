# Caller Attribute Inference Service

Real-time CPU voice attribute inference service built with FastAPI and ONNX Runtime. Estimates caller **gender** (primary) and **language** (secondary), surfaces an explicit **`audio_quality`** signal (`good | degraded | insufficient`), and abstains to `"unknown"` on silent, noisy, short, corrupt, or low-confidence inputs—with zero audio disk persistence.

---

## 1. Architecture

```text
app/
  main.py                  FastAPI app, Predictor startup warmup, router registration
  core/
    settings.py            Centralized Settings and calibrated thresholds/model/streaming constants
    schemas.py             Pydantic contracts (Attribute, AnalyzeResponse, StreamAnalyzeResponse)
  apis/
    health.py              GET /healthz
    ui.py                  GET / (serves frontend/index.html)
    analyze.py             POST /analyze (bounded multipart upload -> worker thread -> cleanup)
    ws_analyze.py          WS /ws/analyze (6s bounded ring buffer, PCM16 + resampling, EMA smoothing)
  helpers/
    decoder.py             In-memory decoding (soundfile BytesIO + ffmpeg stdin/stdout pipe)
    signal.py              Active speech window selection, temperature softmax, quality calibration
    streaming.py           BoundedAudioBuffer (<=6s) and QualityWeightedSmoother
  service/
    audio.py               AudioQualityReport and frame/spectral VAD + SNR + tone/clipping gating
    inference.py           ONNX CPU sessions for gender and INT8 VoxLingua107 language ID
  tests/                   Unit, API, and WebSocket tests (pytest)
frontend/
  index.html               Single-page vanilla HTML/JS UI (Upload/Record + Live Mic AudioWorklet)
benchmarks/
  eval_pipeline.py         Held-out Google FLEURS test + 20 negative edge-case eval harness
  EVAL_CARD.md             Detailed accuracy, calibration, latency, and limitations report
```

---

## 2. Quickstart & Commands

### Run with Docker (Recommended)
Public ONNX weights are pre-downloaded and cached in `/opt/hf_cache` during image build; no private tokens or runtime downloads are needed.

```bash
docker compose up --build
```
- UI: `http://localhost:8000/`
- Health: `GET http://localhost:8000/healthz` -> `{"ok": true}`
- REST: `POST http://localhost:8000/analyze` (`multipart/form-data` field `audio`)
- WebSocket: `ws://localhost:8000/ws/analyze`

Run the test suite inside the packaged container:
```bash
docker compose run --rm api python -m pytest -v
```

### Run Locally (Python 3.12+)
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run tests locally:
```bash
python -m pytest -v
```

Run the reproducible evaluation harness (`Google FLEURS test` `en_us` + `hi_in` across 7 conditions + 20 negative edge cases):
```bash
python benchmarks/eval_pipeline.py
```

---

## 3. API Endpoints

### `GET /healthz`
Returns `{"ok": true}`.

### `GET /`
Serves `frontend/index.html` with two tabs:
- **Upload / Record:** File upload or browser `MediaRecorder` clip preview -> `POST /analyze`.
- **Live Mic:** `AudioWorklet` capture (automatic `ScriptProcessorNode` fallback) streaming PCM16 frames to `WS /ws/analyze` with mic level meter, progressive predictions, confidence bars, `Stop & Flush`, `Reset`, and event log.

### `POST /analyze`
Accepts `multipart/form-data` with field `audio` (WAV, FLAC, OGG, MP3, WebM/Opus, M4A) up to `MAX_UPLOAD_BYTES` (default `15 MB`, returning HTTP `413` if exceeded). Corrupt/empty/silent/too-short payloads fail gracefully with HTTP `200`, `audio_quality: "insufficient"`, and `"unknown"` (`0.0`).

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.8711 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.9124 },
  "processing_ms": 172,
  "audio_quality": "good|degraded|insufficient"
}
```

### `WS /ws/analyze`
Accepts raw little-endian PCM16 binary audio frames (default `16000 Hz` mono) and JSON control frames:
- `{"type": "config", "sample_rate": 48000, "channels": 1}` — sets client PCM format (`8000–96000 Hz`, `1–2` channels; resampled to `16 kHz` mono).
- `{"type": "flush"}` — forces final evaluation (`"is_final": true`) over the current `<= 6.0 s` buffer.
- `{"type": "reset"}` — clears the buffer and quality-weighted EMA smoother.
- `{"type": "ping"}` — returns `{"type": "pong"}`.

Malformed frames return `{"type": "error", ...}` without terminating the session. Buffers and smoother state are cleared on `reset` and on disconnect.

---

## 4. Pre-Implementation Model Research, Choices & Licenses

Before building the service, candidate public models were researched and screened for each attribute against the assessment's `< 500 ms` CPU latency budget, permissive commercial licensing, ONNX/runtime footprint, and calibration/label alignment (`app/scripts/benchmark_gender_models.py`, `app/scripts/benchmark_language_lid.py`):

### Selected Production Models
| Attribute | Model | Format & Size | License | Why Chosen / Status |
|---|---|---|---|---|
| **Gender** *(Primary)* | `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2` | ECAPA-TDNN (`C=1024`), INT8 ONNX (`15.31 MB`) | **MIT** | Clear 2-class problem with strong public baselines; achieved `96.0%` clean (`97.9%` selective on FLEURS `test`), noise/codec resilience, ~`110 ms` CPU inference on 5s audio, and zero PyTorch dependency (`do_normalize=false`, log-mel + CMN inside graph). |
| **Language** *(Secondary)* | `christopherthompson81/voxlingua107-lid-onnx` | ECAPA-TDNN (`107` classes), dynamically quantized to INT8 excluding the 2 DFT Conv1D nodes (`21.97 MB` vs `82.64 MB` FP32) | **Apache-2.0** | Lightweight ECAPA architecture compatible with ONNX Runtime; maps all `107` logits dynamically from `lang_map.json` to ISO codes (`20 -> en`, `35 -> hi`, etc.; UI shows readable names like `en (English)` and `hi (Hindi)`). Run on a `3.0 s` active sub-window (`LANGUAGE_MAX_SECONDS=3.0`) so combined gender + language stays `< 500 ms` (`93.3%` selective accuracy on FLEURS `test`). Toggleable via `DIALFLO_ENABLE_LANGUAGE=false`. |
| **Age Bracket** *(Evaluated, Left `unknown`)* | *(None shipped)* | — | — | None of the researched models satisfied commercial licensing, `18-30/31-45/46-60/60+` bracket calibration, and the remaining `~225 ms` p95 CPU budget (details below). |

### Candidate Models Researched Beforehand
- **Gender candidates:**
  - `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2` (`15.31 MB` INT8 ECAPA-TDNN, MIT) — **Selected** (`92.5–114.6 ms` 5s CPU baseline, `96.0%` on FLEURS `dev`).
  - `prithivMLmods/Common-Voice-Gender-Detection-ONNX` (`95.4 MB` INT8 Wav2Vec2-base, Apache-2.0) — Larger ~6x footprint and Common Voice English bias.
  - `AhmedReda25300/SpeechX` (`41.3 MB` FP16 Whisper-base, Apache-2.0) — No pre-quantized INT8 checkpoint on HF; `WhisperFeatureExtractor` pads every input to 30s (`3000` frames), making CPU latency unsuitable.
  - `Cis-Labs/wav2vec2-large-robust-24-age-gender` (`1.27 GB` FP32, Apache-2.0) — Exceeds 500 ms CPU budget and requires PyTorch + Transformers.
- **Language candidates (FP32 vs. INT8 benchmarked on 200 FLEURS `dev` clips):**
  - `christopherthompson81/voxlingua107-lid-onnx` **FP32** (`82.64 MB`, Apache-2.0): `92.5%` accuracy on `5.0 s`, but `178.5 ms p50 / 202.2 ms p95` pushed combined WebM/Opus `p95` near `500 ms`.
  - `christopherthompson81/voxlingua107-lid-onnx` **Dynamic INT8 (`int8_dynamic_ecapa`)** (`21.97 MB`, Apache-2.0) — **Selected**: `3.76x` smaller, `88.5%` raw / `95.1%` selective@0.65 on `3.0 s` (`75.9 ms p50 / 95.6 ms p95` standalone), fitting comfortably alongside gender inside the `500 ms` budget.
- **Age candidates (all rejected rather than returning unreliable guesses):**
  - `audeering/wav2vec2-large-robust-24-ft-age-gender` / `-6-ft-age-gender` & `AlphaAvatar/persona-speaker-attribute-onnx` (`~363 MB–1.2 GB`): **`CC-BY-NC-SA-4.0` non-commercial license** and uncalibrated continuous `[0,1]` regression.
  - `Cis-Labs/wav2vec2-large-robust-24-age-gender` (`1.27 GB` FP32, Apache-2.0): `6.95 yrs` MAE / `43.8%` decade accuracy; exceeds entire 500 ms CPU budget.
  - `empiriolabsai/speaker-age` (`2.32 GB` FP32 `wav2vec2-bert`, Apache-2.0): Oversized for CPU/memory budget and Common Voice decade classes (`30s`, `40s`) straddle `18-30 / 31-45 / 46-60`.
  - `versae/wav2vec2-base-finetuned-coscan-age_group` (`378 MB` FP32, Apache-2.0): Domain/bracket mismatch (`[0,20), [20,40), [40,60), [60,80)`).
  - `griko/age_reg_ann_ecapa_timit` (Apache-2.0): TIMIT-only read speech + heavy `torch` / `speechbrain` / `tensorflow` stack with no calibrated bracket probabilities.

---

## 5. Inference & Quality-Gating Pipeline

1. **In-Memory Decoding (`app/helpers/decoder.py`):** `soundfile` (`io.BytesIO`) fast path for WAV/FLAC/OGG, falling back to an in-memory `ffmpeg` `pipe:0 -> pipe:1` subprocess (`-threads 1`, container header hinting) for WebM/Opus, MP3, and M4A; capped at `30.0 s`, normalized to `16 kHz` mono `float32`.
2. **Quality Gating (`app/service/audio.py`):** Computes duration, RMS dBFS, clipping ratio, 20 ms frame spectral flatness, voice-band energy ratio (`80–3800 Hz`), stationary single/dual-tone rejection (`TONE_TOP_BINS=6`), active speech duration, and estimated SNR:
   - `insufficient`: `< 0.5 s` duration, `< 0.45 s` active speech, near-silence, `> 15%` clipping, stationary/dial tones, or `< 3 dB` SNR -> skips ONNX and returns `"unknown"` (`0.0`).
   - `degraded`: short speech (`< 1.5 s`), moderate clipping (`> 2%`), low volume, or `< 12 dB` SNR -> runs inference and scales confidence (`min(0.88, 0.85 * p)`).
   - `good`: clean speech `>= 1.5 s`.
3. **Inference & Calibration (`app/service/inference.py`):**
   - Selects the highest-energy contiguous `5.0 s` speech window (`select_active_window`) for gender and `3.0 s` sub-window for language (`>= 1.0 s` minimum, `< 2.0 s` scaled by `0.78`).
   - Applies temperature-scaled softmax (`T=1.4` gender, `T=1.1` language) and abstains to `"unknown"` below `0.65`.
   - Runs in `asyncio.to_thread` with ONNX `intra_op_num_threads <= 2` and `allow_spinning=0` to avoid thread contention in containers.

---

## 6. Measured Latency & Memory

| Environment / Workload | `p50` | `p95` | Notes |
|---|---|---|---|
| **Docker Linux Container (`5s` WAV, `POST /analyze`)** | **172.0 ms** | **241.0 ms** | Both gender + INT8 language active (`api` `processing_ms`, `n=7`) |
| **Docker Linux Container (`5s` WebM/Opus, `POST /analyze`)** | **255.0 ms** | **361.9 ms** | Includes in-memory `ffmpeg` Opus decode (`n=7`) |
| **Local Host Windows (`5s` real FLEURS WAV, `n=20`)** | **236.0 ms** | **353.1 ms** | Full HTTP E2E via `TestClient` |
| **Local Host Windows (`5s` real FLEURS WebM/Opus, `n=20`)** | **269.8 ms** | **339.3 ms** | Full HTTP E2E via `TestClient` |
| **Process RSS Memory (`gender-only` / `full`)** | `169.8 MB` | `209.9 MB` | Baseline imports `76.1 MB`; `+93.7 MB` gender; `+40.0 MB` language |

---

## 7. Evaluation Methodology & Summary (`benchmarks/EVAL_CARD.md`)

Evaluated the single-instance `POST /analyze` pipeline on **200 balanced Google FLEURS `test` clips** (`100 en_us` + `100 hi_in`, `50 MALE + 50 FEMALE` each; speaker-disjoint from FLEURS `dev` used for threshold tuning) across 7 conditions plus **20 negative edge cases**:

- **Clean (`n=200`):** Gender selective accuracy **0.9794** (`0.970` coverage, `0.9794` macro-F1, `0.0764` ECE; `en_us` `1.0000`, `hi_in` `0.9574`); Language selective accuracy **0.9325** (`0.815` coverage, `0.9632` macro-F1, `0.0879` ECE).
- **Stress conditions:** Gender stays at **0.9785–0.9942** selective accuracy across `10 dB` / `5 dB` pink noise, `8 kHz` telephony, `16 kbps` Opus, `2s`, and `1s` chunks; `1s` language drops to `0.115` coverage (`0.7391` selective accuracy) because short clips are aggressively gated to `"unknown"`.
- **Negative edge cases:** **20 / 20 passed** (silence, `<0.5s` bursts, white/pink noise, `35 Hz` rumble, `440 Hz` / `1000 Hz` / `350+440 Hz` tones, severe clipping, `-90 dBFS` signal, empty/corrupt/truncated headers -> `"insufficient"` + `"unknown"`; oversized -> HTTP `413`).

---

## 8. Privacy Guarantees

- **Zero application disk persistence:** `load_audio` decodes strictly via `io.BytesIO` and `ffmpeg` `stdin`/`stdout` pipes (`pipe:0` / `pipe:1`). `/ws/analyze` buffers at most `6.0 s` (`~384 KB`) in RAM and clears both buffer and smoother state on `reset` and disconnect.
- **Request cleanup:** `POST /analyze` releases the payload buffer and closes `UploadFile` in a `finally:` block. Verified `/tmp` inside the Docker container remains empty after uploads.
- **Privacy-safe logging:** Logs emit only `contact_id`, byte count, `audio_quality`, quality reason, attribute predictions/confidences, and `processing_ms`—never audio bytes or filenames.

---

## 9. Limitations

1. **Starlette `UploadFile` spooling `> 1 MB`:** Typical `5–15 s` WAV/WebM payloads (`< 1 MB`) stay in RAM; multipart payloads larger than `1 MB` are temporarily spooled by Starlette's `SpooledTemporaryFile` until `await audio.close()` removes them at request end.
2. **FLEURS lacks `speaker_id`:** Although FLEURS `dev` and `test` have disjoint speakers, `test.tsv` has no `speaker_id` column, so utterances within the 200-clip sample may share anonymous speakers.
3. **Language ID vs. dialect/accent & abstention:** VoxLingua107 classifies spoken **language** (`en`, `hi`, `ta`, `mr`, etc.) rather than regional dialect or accent (US, UK, and Indian English all predict `en`). High-precision thresholding (`0.65` + `degraded` scaling) abstains on `18.5%` of clean clips (`25%` on `hi_in`) and `88.5%` of `1s` clips; Hindi errors skew toward `gu`/`ur`/`pa` and `8 kHz` narrowband speech (`hi` selective recall `0.714`).
4. **Hindi male gender recall & conservative `ECE`:** Clean `hi_in` male recall is `0.918` (`female: 1.000`), and the `0.85x` `degraded` multiplier intentionally under-reports confidence on noisy/low-gain clips (`ECE = 0.12–0.19`).
5. **`age_bracket` unimplemented:** Returns `"unknown"` (`0.0`) rather than shipping a slow, non-commercial, or uncalibrated model.
6. **In-process model coupling & horizontal scalability:** Both ONNX models are currently loaded directly in the FastAPI server's memory (`~210 MB` RSS per worker). Although CPU-bound decoding and inference are offloaded via `asyncio.to_thread` so they do not block the async event loop directly, heavy concurrent load can still saturate the server's worker thread pool, CPU cores, and memory. For higher throughput, FastAPI can act as a thin producer that publishes incoming audio bytes to a message queue (e.g., Redis Streams, RabbitMQ, or Kafka) to be consumed independently by dedicated inference workers, decoupling API ingestion from model execution so each tier scales independently.
