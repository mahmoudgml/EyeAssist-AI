# EyeAssist AI — Configuration & JSON Reference

**Last Audited:** 2026-12-07  
**Scope:** Complete inventory of all **23 JSON files**, package/build/container configuration files, environment variables, and identified schema inconsistencies across Phase 1 and Phase 2.

---

## 1. Complete JSON File Inventory (23 Files)

Every JSON file in the repository is classified below by role, schema, owner, and runtime requirement:

### 1.1 Test Fixtures & Evaluation Datasets (Not Required by Production Server at Runtime)

| File Path | Classification | Owner | Top-Level Schema Keys | Required at Runtime? |
| :--- | :--- | :--- | :--- | :---: |
| [shared/golden_test_vectors.json](../shared/golden_test_vectors.json) | Phase 1 Parity Fixture (`schemaVersion: 3`) | Phase 1 (`export_golden_vectors.py`) | `schemaVersion`, `calibrationTargets`, `expectedProfile`, `expectedReport`, `inferenceSequence` | **No** (Tests only) |
| [word_prediction/data/benchmark_eval_v1.json](../word_prediction/data/benchmark_eval_v1.json) | Phase 2 Evaluation Dataset (`120` prompts + `4` isolation cases) | Phase 2 (`benchmark.py`) | `schema_version`, `name`, `license`, `description`, `cases`, `personalization_cases` | **No** (Benchmarks only) |

### 1.2 Phase 1 Historical Webcam Calibration & Evaluation Artifacts (12 Files — Preserved History)

| File Path | Classification | Top-Level Schema Keys | Required at Runtime? |
| :--- | :--- | :--- | :---: |
| `models/calibration_profile.json` *(excluded from Git)* | **Duplicate legacy Run #1** webcam calibration profile *(intentionally excluded from Git; see canonical copy in [reports/run1_baseline/calibration_profile_run1.json](../reports/run1_baseline/calibration_profile_run1.json))* | `version`, `featureMean`, `featureStd`, `weightsX`, `weightsY`, `neutralHeadYaw`, `neutralHeadPitch`, `neutralHeadRoll`, `neutralInterOcular`, `cvMeanError`, `lambdaX`, `lambdaY`, `metadata` | **No** (Generated per user on device) |
| `webcam_eval_report.json` *(excluded from Git)* | **Duplicate legacy Run #1** root-level webcam evaluation output *(intentionally excluded from Git; see canonical copy in [reports/run1_baseline/webcam_eval_report_run1.json](../reports/run1_baseline/webcam_eval_report_run1.json))* | `targetsEvaluated`, `screenResolutionPx`, `normalizedError`, `pixelError`, `performance`, `deviceInfo` | **No** |
| [reports/run1_baseline/calibration_profile_run1.json](../reports/run1_baseline/calibration_profile_run1.json) | Canonical historical Run #1 calibration profile (schema v1/v2) | Same as `models/calibration_profile.json` | **No** |
| [reports/run1_baseline/webcam_eval_report_run1.json](../reports/run1_baseline/webcam_eval_report_run1.json) | Canonical historical Run #1 evaluation report | Same as `webcam_eval_report.json` | **No** |
| `reports/run2_improved/calibration_profile_run2.json` | Historical Run #2 calibration profile (schema v3: `neutralFaceCenterX/Y`) | `version`, `featureMean`, `featureStd`, `weightsX`, `weightsY`, `neutralFaceCenterX`, `neutralFaceCenterY`, `neutralHeadYaw`, `neutralHeadRoll`, `neutralInterOcular`, `cvMeanError`, `lambdaX`, `lambdaY`, `metadata` | **No** |
| `reports/run2_improved/webcam_eval_report_run2.json` | Historical Run #2 evaluation report | `targetsEvaluated`, `screenResolutionPx`, `normalizedError`, `pixelError`, `performance`, `deviceInfo` | **No** |
| `reports/run3_jitter/calibration_profile_run3.json` | Historical Run #3 calibration profile (schema v3) | Same as Run #2 | **No** |
| `reports/run3_jitter/webcam_eval_report_run3.json` | Historical Run #3 evaluation report *(adds `fixationStability`)* | `targetsEvaluated`, `screenResolutionPx`, `normalizedError`, `pixelError`, `fixationStability`, `performance`, `deviceInfo` | **No** |
| `reports/run4_clean_eval/calibration_profile_run4.json` | Historical Run #4 calibration profile (schema v3) | Same as Run #2 | **No** |
| `reports/run4_clean_eval/webcam_eval_report_run4.json` | Historical Run #4 clean 12-point unseen-target eval report | Same as Run #3 | **No** |
| `reports/run5_reproducibility/calibration_profile_run5.json` | Historical Run #5 reproducibility calibration profile (schema v3) | Same as Run #2 | **No** |
| `reports/run5_reproducibility/webcam_eval_report_run5.json` | Historical Run #5 reproducibility eval report | Same as Run #3 | **No** |

### 1.3 Phase 2 Saved Benchmark Result Artifacts (9 Files — Preserved History)

All 9 files under [reports/word_prediction/](../reports/word_prediction/) share the exact schema:
`model_id`, `overall`, `latency_ms`, `resources`, `per_slice`, `personalization`, `metadata`, `sample_diagnostics`.

- `bench_B0_builtin_aac_only.json` — Built-in AAC baseline (zero `wordfreq`, zero neural).
- `bench_B0_wordfreq_plus_aac.json` — `wordfreq` + AAC baseline (zero neural).
- `bench_H1_qwen2_5_0_5b.json` & `bench_H1_qwen2_5_0_5b_v3.json` — `Qwen/Qwen2.5-0.5B` (v1 & v3 wrapper).
- `bench_H2_qwen3_0_6b_base.json` — `Qwen/Qwen3-0.6B-Base` (v3 wrapper).
- `bench_H3_dual_distilgpt2_aragpt2.json`, `_v2.json`, `_v3.json` — `distilgpt2` + `aragpt2-base` (v1, v2, v3 wrapper).
- **`bench_H4_dual_gpt2_aragpt2.json`** — Selected default `gpt2` + `aragpt2-base` (final v3 wrapper).

*(None of these 9 benchmark JSONs are required at runtime.)*

---

## 2. Package, Build & Container Configuration Files

| File | Module | Purpose |
| :--- | :--- | :--- |
| [.gitignore](../.gitignore) | Repo | Excludes `.venv/`, `.cache/`, `runtime_data/`, `*.sqlite3`, `*.egg-info/`, Flutter build dirs. |
| [python_prototype/pyproject.toml](../python_prototype/pyproject.toml) & `requirements.txt` | Phase 1 | Python package metadata, `pytest`/`ruff` config, `mediapipe`/`opencv`/`numpy` dependencies. |
| [flutter_plugin/eye_assist_gaze/pubspec.yaml](../flutter_plugin/eye_assist_gaze/pubspec.yaml) & `analysis_options.yaml` | Phase 1 | Flutter plugin manifest (`Android` + `iOS` plugin classes) and Dart lint rules. |
| [flutter_plugin/eye_assist_gaze/android/build.gradle](../flutter_plugin/eye_assist_gaze/android/build.gradle) & `AndroidManifest.xml` | Phase 1 | Android Gradle dependencies (`CameraX`, `com.google.mediapipe:tasks-vision`). |
| [flutter_plugin/eye_assist_gaze/ios/eye_assist_gaze.podspec](../flutter_plugin/eye_assist_gaze/ios/eye_assist_gaze.podspec) | Phase 1 | iOS CocoaPods spec (`MediaPipeTasksVision`, `AVFoundation`). |
| [word_prediction/pyproject.toml](../word_prediction/pyproject.toml) & `requirements.txt` | Phase 2 | Package `eye-assist-prediction`, optional extras (`[api]`, `[lexical]`, `[neural]`, `[dev]`, `[all]`), `ruff` & `pytest` config. |
| [word_prediction/Dockerfile](../word_prediction/Dockerfile) & [docker-compose.yml](../word_prediction/docker-compose.yml) | Phase 2 | Container image (`python:3.12-slim` + CPU PyTorch) and local volume/env orchestration. |

---

## 3. Environment Variables Reference (Phase 2)

| Variable | Default | Read By | Behavior |
| :--- | :--- | :--- | :--- |
| `EYE_ASSIST_PROFILE` | `auto` | `registry.py`, `run_server.py`, `Dockerfile` | `auto` (tries `dual_gpt2_aragpt2` → `dual_distilgpt2_aragpt2` → `qwen2_5_0_5b` → `lightweight`), or explicit profile name. |
| `EYE_ASSIST_OFFLINE` | `1` | `registry.py`, `run_server.py`, `Dockerfile` | `1` enforces `local_files_only=True` (zero external network calls). |
| `EYE_ASSIST_CACHE_DIR` | `word_prediction/.cache/hf_models` | `registry.py`, `Dockerfile` | Root directory containing pinned model checkpoints. |
| `EYE_ASSIST_DB_PATH` | `word_prediction/runtime_data/personalization.sqlite3` | `registry.py`, `Dockerfile` | SQLite database path for isolated per-user personalization. |
| `EYE_ASSIST_PREFER_WORDFREQ` | `1` | `registry.py`, `docker-compose.yml` | `0` disables `wordfreq` and uses `BuiltInLexiconProvider` exclusively. |
| `EYE_ASSIST_IN_MEMORY_STORE` | `0` | `registry.py` | `1` uses ephemeral `InMemoryPersonalizationStore` (when `EYE_ASSIST_DB_PATH` is unset). |
| `HF_HUB_DISABLE_XET` | `1` | `run_single_candidate.py` | Disables `hf_xet` Rust CAS transport on Windows to prevent 0-byte CDN stalls. |

*(Phase 1 uses typed `GazeTrackerConfig` / CLI arguments rather than environment variables.)*

---

## 4. Configuration & Schema Inconsistencies Identified

1. **Legacy Run #1 Files Outside `reports/`:** `models/calibration_profile.json` (which contains deprecated `neutralHeadPitch` instead of v3 `neutralFaceCenterX/Y`) and root `webcam_eval_report.json` are leftover Run #1 artifacts. They are harmless and unused at runtime, but developers should treat `reports/run4_clean_eval/` and `reports/run5_reproducibility/` as the canonical v3 reference artifacts.
2. **Dual `requirements.txt` + `pyproject.toml`:** Both `python_prototype/` and `word_prediction/` maintain `pyproject.toml` (primary) alongside `requirements.txt` (convenience snapshot). Keep `pyproject.toml` as the single source of truth for dependencies.
