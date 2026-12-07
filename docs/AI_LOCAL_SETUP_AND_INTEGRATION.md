# EyeAssist AI — Local Setup & Team Integration Guide

**Scope:** Exact local installation, execution, API testing, and Flutter / `.NET` / DevOps integration steps on Windows PowerShell 5.1 (and Linux/macOS equivalents). **No cloud deployment is used.**

---

## 1. Phase 1 — Running Gaze Tracking Locally (Python Webcam Prototype)

```powershell
# 1. Activate the Phase 1 virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 2. Run Phase 1 lint & all 36 automated tests
word_prediction\.venv\Scripts\ruff.exe check python_prototype
.\.venv\Scripts\pytest.exe python_prototype\tests -v

# 3. Run the live webcam calibration & tracking prototype
# (models/face_landmarker.task is included in this repository for clean-clone availability)
.\.venv\Scripts\python.exe python_prototype\scripts\run_webcam_prototype.py --camera-index 0 --fullscreen
```

---

## 2. Phase 2 — Running Word Prediction Locally (Offline FastAPI Service)

### 2.1 Install Isolated Environment
```powershell
uv venv word_prediction\.venv --python 3.12
uv pip install --python word_prediction\.venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu -e "word_prediction[all]"
```

### 2.2 Download Pinned Checkpoints Once (`1,060 MB` total)
```powershell
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\download_models.py --profile dual_gpt2_aragpt2
```

### 2.3 Launch Local FastAPI Server (`100%` Offline)
```powershell
# Same-machine / Android USB (`adb reverse tcp:8000 tcp:8000`):
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 127.0.0.1 --port 8000

# Physical phone over Wi-Fi LAN:
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 0.0.0.0 --port 8000

# No-model lightweight fallback (zero neural weights, <1ms latency):
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --profile lightweight --port 8000
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

### 2.4 Quick API Smoke Test (`curl.exe`)
```powershell
# Health check
curl.exe -s http://127.0.0.1:8000/api/v1/health

# Arabic next-word prediction
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/predict `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"لو سمحت أنا محتاج \",\"max_suggestions\":4,\"user_id\":\"patient_01\"}"

# Record spoken sentence for isolated personalization
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/personalization/learn `
  -H "Content-Type: application/json" `
  -d "{\"user_id\":\"patient_01\",\"text\":\"الدكتور طارق زارني اليوم\",\"selected_suggestion\":true}"
```

### 2.5 Run Phase 2 Lint & All 15 Automated Tests
```powershell
word_prediction\.venv\Scripts\ruff.exe check --config word_prediction\pyproject.toml word_prediction
word_prediction\.venv\Scripts\pytest.exe -c word_prediction\pyproject.toml word_prediction\tests -v
```

---

## 3. Team Integration Contracts

### 3.1 Flutter Integration (Gaze + Word Prediction)
- **Gaze Plugin (`eye_assist_gaze`):** Add `path: ../flutter_plugin/eye_assist_gaze` in `pubspec.yaml`, bundle [models/face_landmarker.task](../models/face_landmarker.task) in Android `assets/` and iOS Runner Resources, grant camera permissions, and advance dwell timers **only when `gazePoint.isSelectionSafe == true`**. (Full walkthrough: [docs/FLUTTER_TEAM_NEXT_STEPS.md](FLUTTER_TEAM_NEXT_STEPS.md).)
- **Word Prediction Bar:** Call `POST /api/v1/predict` with `100 ms` debounce, apply `replace_length` + `insert_text` to `TextEditingController`, enforce the **Dwell-Freeze Rule** (never swap suggestion labels while the user is dwelling on a suggestion tile), and call `POST /api/v1/personalization/learn` when the user triggers **Speak / TTS**.
- **Physical Phone Networking:**
  - **Android USB (Easiest):** Run `adb reverse tcp:8000 tcp:8000` and point Flutter to `http://127.0.0.1:8000`.
  - **Android Emulator:** Point Flutter to `http://10.0.2.2:8000`.
  - **Wi-Fi LAN (Android / iOS):** Start server with `--host 0.0.0.0 --port 8000`, allow inbound TCP `8000` in Windows Defender Firewall, enable dev cleartext HTTP (`usesCleartextTraffic="true"` on Android / `NSAllowsLocalNetworking` on iOS), and point Flutter to `http://<PC_LAN_IPV4>:8000`.

### 3.2 `.NET` Backend & DevOps Integration
- **`.NET 8` `HttpClient`:** Register a typed client targeting `http://127.0.0.1:8000` (or `http://word-prediction-api:8000` inside Docker) to proxy `/api/v1/predict` and sync `PersonalizationSnapshot` JSON blobs via `GET`/`PUT /api/v1/personalization/{user_id}`.
- **Docker Compose:** Pre-download models once into `word_prediction/.cache/hf_models`, then run `docker compose up --build -d` inside `word_prediction/` (mount `.cache/hf_models` and `runtime_data`, keep `--workers 1`, allocate `2.5 GB` RAM for `dual_gpt2_aragpt2`).
- Complete copy-pasteable Dart and C# snippets are maintained in [docs/word_prediction/API_AND_INTEGRATION_GUIDE.md](word_prediction/API_AND_INTEGRATION_GUIDE.md).

---

## 4. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `neural_loaded: false` on `/api/v1/health` | `H4` weights not downloaded in `.cache/hf_models` while `EYE_ASSIST_OFFLINE=1` | Run `download_models.py --profile dual_gpt2_aragpt2` once, or intentionally use `lightweight` fallback. |
| Hugging Face download stalls at `0` bytes on Windows | `hf_xet` CDN stall | Use `scripts/download_models.py` (uses `curl.exe -fL -C -` with automatic resume). |
| Phone cannot reach `http://<PC_IP>:8000` | Server bound to `127.0.0.1` or Windows Firewall blocking port `8000` | Start with `--host 0.0.0.0 --port 8000` and add inbound TCP `8000` firewall rule, or use `adb reverse tcp:8000 tcp:8000`. |
| Want zero `wordfreq` CC BY-SA 4.0 data dependency | Compliance / minimal RAM preference | Set `EYE_ASSIST_PREFER_WORDFREQ=0` to use `BuiltInLexiconProvider` exclusively. |
