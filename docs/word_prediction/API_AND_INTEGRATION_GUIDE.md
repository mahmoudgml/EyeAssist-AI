# Phase 2 API Reference, Client Integration & DevOps Handoff Guide

**Subsystem:** EyeAssist Phase 2 — Bilingual AAC Word Prediction (`eye-assist-prediction` `v0.1.0`)  
**Source Package:** [`word_prediction/`](../../word_prediction/)  
**FastAPI Application:** [`app.py`](../../word_prediction/src/eye_assist_prediction/api/app.py)

---

## 1. Intended Integration Architecture

The Python prediction engine ([`predictor.py`](../../word_prediction/src/eye_assist_prediction/core/predictor.py)) is completely decoupled from HTTP transport and exposed locally through FastAPI (`uvicorn`).

### Preferred Production Architecture: `Flutter → .NET Backend → Python FastAPI`

```mermaid
flowchart LR
    subgraph Mobile["Flutter Mobile App (Patient Mode)"]
        KB["Gaze Virtual Keyboard\n+ 4-Slot Suggestion Bar"]
        TTS["Speak / TTS Button"]
    end

    subgraph DotNet["ASP.NET Core Backend (.NET)"]
        Gateway["Authenticated API Proxy\n+ Patient Auth & DB"]
    end

    subgraph PyPred["Python Word Prediction Service (FastAPI :8000)"]
        API["/api/v1/predict\n/api/v1/personalization/*"]
        Engine["Hybrid Predictor\n(GPT-2 + AraGPT2 + AAC + SQLite)"]
    end

    KB -->|"HTTPS (Authenticated)"| Gateway
    TTS -->|"HTTPS (Authenticated)"| Gateway
    Gateway -->|"POST /api/v1/predict\nPOST /api/v1/personalization/learn\nGET / PUT /api/v1/personalization/{user_id}"| API
    API --> Engine
```

1. **Intended Final Architecture (`Flutter → .NET Backend → Python FastAPI`):** The Flutter Patient Mode app communicates exclusively with the authenticated ASP.NET Core (`.NET`) Backend. The `.NET` Backend proxies `/api/v1/predict` and `/api/v1/personalization/learn` to the internal Python FastAPI service (`http://word-prediction-api:8000` or `http://127.0.0.1:8000`) and persists/hydrates each patient's `PersonalizationSnapshot` via `GET`/`PUT /api/v1/personalization/{user_id}`.
2. **Optional Local Development / Testing Arrangement (`Flutter → Python Direct`):** Direct `Flutter → Python` over USB (`adb reverse`) or private Wi-Fi LAN is supported **only as an optional local development/testing shortcut** when the `.NET` Backend is not running; it is **not** the preferred final architecture.

---

## 2. REST API Contract (`OpenAPI 3.1`)

When the server is running, interactive documentation is served automatically at:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

### 2.1 `GET /api/v1/health`

Returns engine readiness, loaded model checkpoints, lexical backend, and supported languages.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "ready": true,
  "model_id": "hybrid(dual(openai-community/gpt2@607a30d7+aubmindlab/aragpt2-base@257d7289)+wordfreq_plus_aac)",
  "neural_loaded": true,
  "lexical_backend": "wordfreq_plus_aac",
  "supported_languages": ["ar", "en", "mixed"],
  "uptime_seconds": 42.18
}
```

---

### 2.2 `POST /api/v1/predict`

Computes top-`K` (default `4`) context-aware current-word completions or next-word predictions.

- **Mid-word (`text` does NOT end with whitespace):** Runs `prefix_completion` (`replace_length = len(active_prefix)`).
- **Word boundary (`text` ends with whitespace, e.g. `"أنا محتاج "`):** Runs `next_word` (`replace_length = 0`).
- **Empty buffer (`text == ""` or whitespace-only):** Returns `empty` high-frequency AAC sentence starters in `language_hint` (`"ar"` or `"en"`).

**Request Body (`PredictRequest`, `extra="forbid"`):**
```json
{
  "text": "لو سمحت أنا محتاج ",
  "cursor_position": null,
  "max_suggestions": 4,
  "language_hint": "auto",
  "user_id": "patient_01"
}
```

| Field | Type | Default | Constraints / Notes |
| :--- | :--- | :--- | :--- |
| `text` | `string` | `""` | `0..2000` chars. Trailing space is meaningful! |
| `cursor_position` | `int \| null` | `null` | Optional `>= 0` cursor character index (defaults to end of `text`). |
| `max_suggestions` | `int` | `4` | `1..10` (Patient Mode UI uses `4`). |
| `language_hint` | `string` | `"auto"` | `"auto"`, `"ar"`, or `"en"`. Overrides script auto-detection when buffer is empty or ambiguous. |
| `user_id` | `string \| null` | `null` | Optional `1..128` chars (`[A-Za-z0-9_.-]`). Enables isolated patient personalization. |

> **Strict Schema Note:** `PredictRequest` enforces `extra="forbid"`. Unknown fields (such as `append_trailing_space`) are rejected with `HTTP 422`. Trailing spaces are always included automatically in `SuggestionItem.insert_text`.

**Response (`200 OK`, `PredictResponse`):**
```json
{
  "suggestions": [
    {
      "text": "مساعدة",
      "insert_text": "مساعدة ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.94,
      "source": "hybrid_lm"
    },
    {
      "text": "أن",
      "insert_text": "أن ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.81,
      "source": "hybrid_lm"
    },
    {
      "text": "في",
      "insert_text": "في ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.72,
      "source": "hybrid_lm"
    },
    {
      "text": "حاجة",
      "insert_text": "حاجة ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.65,
      "source": "hybrid_lm"
    }
  ],
  "detected_language": "ar",
  "target_language": "ar",
  "prediction_mode": "next_word",
  "active_prefix": "",
  "latency_ms": 141.24,
  "model_id": "hybrid(dual(openai-community/gpt2@607a30d7+aubmindlab/aragpt2-base@257d7289)+wordfreq_plus_aac)",
  "fallback_used": false
}
```

**Deterministic Text-Buffer Update Formula (Zero Client Tokenization Required):**
```text
newBuffer = currentBuffer.substring(0, currentBuffer.length - suggestion.replace_length) + suggestion.insert_text
```

---

### 2.3 Personalization Endpoints (Isolated by `user_id`)

- **`POST /api/v1/personalization/learn`** (`LearnEventRequest`, `extra="forbid"`) — Call when the patient commits a sentence (e.g., presses **Speak / TTS**) or selects a suggestion:
  ```json
  {
    "user_id": "patient_01",
    "text": "لو سمحت نادي الدكتور طارق",
    "language": "auto",
    "selected_suggestion": true
  }
  ```
  Returns `{"user_id": "patient_01", "tokens_learned": 5, "status": "recorded"}`.
- **`GET /api/v1/personalization/{user_id}`** — Exports the patient's bounded JSON `PersonalizationSnapshot` (`user_id`, `unigram_counts`, `bigram_counts`, `trigram_counts`, `total_events`, `updated_at_iso`) for `.NET` database storage.
- **`PUT /api/v1/personalization/{user_id}`** — Imports/hydrates a `PersonalizationSnapshot` from the `.NET` Backend into the Python engine (`path user_id` must match `snapshot.user_id`, otherwise `HTTP 422`).
- **`DELETE /api/v1/personalization/{user_id}`** — Wipes all learned history for `user_id` without affecting any other patient (`{"user_id": "...", "deleted": true}`).

### 2.4 Error & Validation Behavior

- **`HTTP 422 Unprocessable Content`:** Returned when unknown fields are sent (`extra="forbid"`), `text` exceeds `2000` chars, `max_suggestions` is outside `1..10`, `user_id` contains disallowed characters (only `[A-Za-z0-9_.-]` permitted), or `PUT` path `user_id` mismatches `snapshot.user_id`.
- **`HTTP 503 Service Unavailable`:** Returned if a request arrives before FastAPI lifespan finishes initializing the prediction engine.

---

## 3. Flutter (`Dart`) Integration & Physical-Phone Networking

### 3.1 Connecting a Physical Phone to the Local PC Server

| Testing Scenario | How to Start Server on PC | `baseUrl` in Flutter App | Extra Setup |
| :--- | :--- | :--- | :--- |
| **Android Physical Phone via USB (Recommended — Zero Firewall Issues)** | `python scripts/run_server.py --host 127.0.0.1 --port 8000` | `http://127.0.0.1:8000` | Run `adb reverse tcp:8000 tcp:8000` once after plugging in USB. |
| **Android Emulator** | `python scripts/run_server.py --host 127.0.0.1 --port 8000` | `http://10.0.2.2:8000` | None (`10.0.2.2` aliases host loopback). |
| **Android / iOS Physical Phone over Wi-Fi LAN** | `python scripts/run_server.py --host 0.0.0.0 --port 8000` | `http://<PC_LAN_IPV4>:8000` *(e.g. `http://192.168.1.25:8000`)* | 1. Find PC IPv4 via `ipconfig`.<br>2. Allow TCP `8000` in Windows Firewall (command below).<br>3. Enable local HTTP cleartext in Android/iOS dev config. |

**Windows Firewall Rule (Run once in Administrator PowerShell for Wi-Fi LAN testing):**
```powershell
New-NetFirewallRule -DisplayName "EyeAssist Word Prediction Dev Port 8000" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow -Profile Private
```

**Mobile Cleartext HTTP Dev Permissions (LAN / Localhost):**
- **Android (`android/app/src/debug/AndroidManifest.xml`):** Add `android:usesCleartextTraffic="true"` on `<application>` in debug/profile builds.
- **iOS (`ios/Runner/Info.plist`):** Set `NSAppTransportSecurity -> NSAllowsLocalNetworking = true`.

### 3.2 Gaze-Safe Suggestion Bar UX Rule (Critical for Eye Tracking)

> [!IMPORTANT]
> **Dwell-Freeze Rule:** When a patient is actively dwelling on one of the 4 suggestion tiles (`gazeFrame.isSelectionSafe && activeTileDwellProgress > 0.15`), **buffer incoming `PredictResponse` updates** until the dwell completes or gaze leaves the suggestion bar. Never mutate suggestion labels underneath an active eye-gaze dwell fixation.

### 3.3 Minimal Ready-to-Use Flutter Client (`word_prediction_client.dart`)

```dart
import 'dart:async';
import 'dart:convert';
import 'package:flutter/widgets.dart';
import 'package:http/http.dart' as http;

class WordSuggestion {
  final String text;
  final String insertText;
  final int replaceLength;
  final double score;
  final String language;

  const WordSuggestion({
    required this.text,
    required this.insertText,
    required this.replaceLength,
    required this.score,
    required this.language,
  });

  factory WordSuggestion.fromJson(Map<String, dynamic> json) => WordSuggestion(
        text: json['text'] as String,
        insertText: json['insert_text'] as String,
        replaceLength: json['replace_length'] as int,
        score: (json['score'] as num).toDouble(),
        language: json['language'] as String,
      );
}

class EyeAssistPredictionClient {
  final String baseUrl;
  final http.Client _http;
  Timer? _debounce;

  EyeAssistPredictionClient({
    this.baseUrl = 'http://127.0.0.1:8000',
    http.Client? httpClient,
  }) : _http = httpClient ?? http.Client();

  Future<List<WordSuggestion>> predict({
    required String text,
    String languageHint = 'auto', // 'auto', 'ar', or 'en' (keyboard layout toggle)
    String? userId,
    int maxSuggestions = 4,
  }) async {
    final uri = Uri.parse('$baseUrl/api/v1/predict');
    final response = await _http
        .post(
          uri,
          headers: const {'Content-Type': 'application/json; charset=utf-8'},
          body: jsonEncode({
            'text': text,
            'max_suggestions': maxSuggestions,
            'language_hint': languageHint,
            if (userId != null) 'user_id': userId,
          }),
        )
        .timeout(const Duration(milliseconds: 800));

    if (response.statusCode != 200) {
      throw Exception('Prediction HTTP ${response.statusCode}: ${response.body}');
    }
    final decoded = jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>;
    final items = decoded['suggestions'] as List<dynamic>;
    return items
        .map((e) => WordSuggestion.fromJson(e as Map<String, dynamic>))
        .toList(growable: false);
  }

  /// Debounced keystroke trigger (100 ms) suitable for virtual keyboard taps/dwells.
  void requestDebounced({
    required String text,
    required String languageHint,
    String? userId,
    required bool Function() isDwellingOnSuggestionBar,
    required void Function(List<WordSuggestion>) onSuggestions,
  }) {
    _debounce?.cancel();
    _debounce = Timer(const Duration(milliseconds: 100), () async {
      try {
        final results = await predict(
          text: text,
          languageHint: languageHint,
          userId: userId,
        );
        if (!isDwellingOnSuggestionBar()) {
          onSuggestions(results);
        }
      } catch (_) {
        // Keep current suggestions visible if local network hiccups
      }
    });
  }

  /// Apply a selected suggestion to the Patient Mode TextEditingController
  /// and immediately request the next-word predictions.
  static void applySuggestion(TextEditingController controller, WordSuggestion suggestion) {
    final current = controller.text;
    final safeKeep = (current.length - suggestion.replaceLength).clamp(0, current.length);
    final updated = current.substring(0, safeKeep) + suggestion.insertText;
    controller.value = TextEditingValue(
      text: updated,
      selection: TextSelection.collapsed(offset: updated.length),
    );
  }

  /// Call when the patient triggers Text-to-Speech (Speak) to personalize future suggestions.
  Future<void> learnCommittedSentence({required String userId, required String text}) async {
    if (text.trim().isEmpty) return;
    final uri = Uri.parse('$baseUrl/api/v1/personalization/learn');
    await _http.post(
      uri,
      headers: const {'Content-Type': 'application/json; charset=utf-8'},
      body: jsonEncode({
        'user_id': userId,
        'text': text,
        'selected_suggestion': true,
      }),
    );
  }

  void dispose() {
    _debounce?.cancel();
    _http.close();
  }
}
```

---

## 4. ASP.NET Core (`.NET 8` C#) Backend Integration Example

The `.NET` Backend team can register a typed `HttpClient` to proxy predictions and persist per-patient `PersonalizationSnapshot` JSON blobs in SQL Server / PostgreSQL:

```csharp
using System.Net.Http.Json;
using System.Text.Json.Serialization;

namespace EyeAssist.Backend.Services.WordPrediction;

public sealed record PredictRequestDto(
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("cursor_position")] int? CursorPosition = null,
    [property: JsonPropertyName("max_suggestions")] int MaxSuggestions = 4,
    [property: JsonPropertyName("language_hint")] string LanguageHint = "auto",
    [property: JsonPropertyName("user_id")] string? UserId = null
);

public sealed record SuggestionItemDto(
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("insert_text")] string InsertText,
    [property: JsonPropertyName("replace_length")] int ReplaceLength,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("language")] string Language,
    [property: JsonPropertyName("source")] string Source
);

public sealed record PredictResponseDto(
    [property: JsonPropertyName("suggestions")] IReadOnlyList<SuggestionItemDto> Suggestions,
    [property: JsonPropertyName("detected_language")] string DetectedLanguage,
    [property: JsonPropertyName("target_language")] string TargetLanguage,
    [property: JsonPropertyName("prediction_mode")] string PredictionMode,
    [property: JsonPropertyName("active_prefix")] string ActivePrefix,
    [property: JsonPropertyName("latency_ms")] double LatencyMs,
    [property: JsonPropertyName("model_id")] string ModelId,
    [property: JsonPropertyName("fallback_used")] bool FallbackUsed
);

public sealed record LearnEventDto(
    [property: JsonPropertyName("user_id")] string UserId,
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("language")] string Language = "auto",
    [property: JsonPropertyName("selected_suggestion")] bool SelectedSuggestion = true
);

public sealed class EyeAssistWordPredictionClient(HttpClient httpClient)
{
    public async Task<PredictResponseDto?> PredictAsync(
        PredictRequestDto request,
        CancellationToken ct = default)
    {
        using var response = await httpClient.PostAsJsonAsync("/api/v1/predict", request, ct);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<PredictResponseDto>(cancellationToken: ct);
    }

    public async Task LearnAsync(LearnEventDto payload, CancellationToken ct = default)
    {
        using var response = await httpClient.PostAsJsonAsync(
            "/api/v1/personalization/learn", payload, ct);
        response.EnsureSuccessStatusCode();
    }

    /// <summary>Export raw JSON snapshot to store in the Patient table in SQL Server.</summary>
    public async Task<string> ExportUserSnapshotJsonAsync(string userId, CancellationToken ct = default)
    {
        using var response = await httpClient.GetAsync(
            $"/api/v1/personalization/{Uri.EscapeDataString(userId)}", ct);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadAsStringAsync(ct);
    }

    /// <summary>Hydrate saved JSON snapshot from SQL Server back into the Python service on login.</summary>
    public async Task HydrateUserSnapshotJsonAsync(
        string userId, string snapshotJson, CancellationToken ct = default)
    {
        using var content = new StringContent(snapshotJson, System.Text.Encoding.UTF8, "application/json");
        using var response = await httpClient.PutAsync(
            $"/api/v1/personalization/{Uri.EscapeDataString(userId)}", content, ct);
        response.EnsureSuccessStatusCode();
    }
}

// Program.cs registration:
// builder.Services.AddHttpClient<EyeAssistWordPredictionClient>(client =>
// {
//     client.BaseAddress = new Uri(builder.Configuration["WordPrediction:BaseUrl"] ?? "http://127.0.0.1:8000");
//     client.Timeout = TimeSpan.FromSeconds(2);
// });
```

---

## 5. DevOps & Docker Deployment Handoff

Container artifacts are ready in [`Dockerfile`](../../word_prediction/Dockerfile) and [`docker-compose.yml`](../../word_prediction/docker-compose.yml).

### 5.1 Pre-Warm Models & Launch via Docker Compose

```bash
cd word_prediction

# 1. Pre-download pinned safetensors checkpoints onto the host volume once (1,060 MB):
python scripts/download_models.py --profile dual_gpt2_aragpt2

# 2. Build and start the offline container:
docker compose up --build -d

# 3. Verify readiness:
curl http://127.0.0.1:8000/api/v1/health
```

### 5.2 Resource Sizing & Operational Characteristics

| Profile (`EYE_ASSIST_PROFILE`) | Recommended Container Memory Limit | Recommended CPU | Disk Volume (`.cache/hf_models`) | Cold Startup | Runtime Network Access |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dual_gpt2_aragpt2` *(Default)* | `2.5 GB` (`1.58 GB` measured RSS) | `2 vCPU` | `1.1 GB` | `~15–18 s` | **None** (`EYE_ASSIST_OFFLINE=1`) |
| `dual_distilgpt2_aragpt2` | `2.0 GB` (`1.42 GB` measured RSS) | `2 vCPU` | `0.9 GB` | `~12–14 s` | **None** (`EYE_ASSIST_OFFLINE=1`) |
| `lightweight` *(Fallback / Low-RAM)* | `512 MB` (`35–182 MB` measured RSS) | `0.5 vCPU` | `0 MB` | `< 2.5 s` | **None** (`EYE_ASSIST_OFFLINE=1`) |

- **Concurrency Note:** Run a **single worker process (`--workers 1`)** per container so the `~1.58 GB` PyTorch weights are not duplicated across worker processes; scale horizontally via container replicas if needed, hydrating user profiles from the `.NET` Backend.
- **Persistent Volumes:**
  - `./.cache/hf_models:/app/.cache/hf_models` (read-only safe once populated)
  - `./runtime_data:/app/runtime_data` (persists `personalization.sqlite3` in SQLite `WAL` mode)

### 5.3 Honest Verification Status

- **Executed & Verified on This Machine:** Python package (`eye-assist-prediction`), offline neural loading (`dual_gpt2_aragpt2`), `ruff` lint (`0` errors), automated `pytest` suite (`15/15` tests), and live local `uvicorn` HTTP server smoke tests (`/api/v1/health`, `/api/v1/predict`, `/api/v1/personalization/*`, `/docs`, `/openapi.json`).
- **Code-Authored & Pending External Toolchain Verification:** Flutter mobile UI integration (`word_prediction_client.dart`), `.NET` C# `HttpClient` integration (`EyeAssistWordPredictionClient.cs`), and `docker compose build` container verification are ready for their respective frontend, backend, and DevOps environments.
