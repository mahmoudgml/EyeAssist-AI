"""Integration tests for the FastAPI REST endpoints and OpenAPI contract."""

from __future__ import annotations

from fastapi.testclient import TestClient

from eye_assist_prediction.api.app import create_app
from eye_assist_prediction.core.predictor import WordPredictor
from eye_assist_prediction.models.lexical_engine import (
    BilingualLexicalEngine,
    BuiltInLexiconProvider,
)
from eye_assist_prediction.personalization.store import InMemoryPersonalizationStore


def _make_test_client() -> TestClient:
    pred = WordPredictor(
        lexical=BilingualLexicalEngine(provider=BuiltInLexiconProvider()),
        neural_lm=None,
        personalization=InMemoryPersonalizationStore(),
    )
    return TestClient(create_app(predictor=pred))


def test_health_and_openapi_endpoints() -> None:
    with _make_test_client() as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["ready"] is True
        assert "ar" in body["supported_languages"]
        assert "en" in body["supported_languages"]

        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        paths = schema.json()["paths"]
        assert "/api/v1/predict" in paths
        assert "/api/v1/personalization/learn" in paths


def test_predict_arabic_english_and_mixed_requests() -> None:
    with _make_test_client() as client:
        # English prefix
        r_en = client.post(
            "/api/v1/predict",
            json={"text": "I want to dr", "max_suggestions": 4, "language_hint": "auto"},
        )
        assert r_en.status_code == 200
        d_en = r_en.json()
        assert d_en["prediction_mode"] == "prefix_completion"
        assert d_en["target_language"] == "en"
        assert len(d_en["suggestions"]) == 4
        assert "drink" in [s["text"] for s in d_en["suggestions"]]

        # Arabic next-word
        r_ar = client.post(
            "/api/v1/predict",
            json={"text": "لو سمحت أنا محتاج ", "max_suggestions": 4},
        )
        assert r_ar.status_code == 200
        d_ar = r_ar.json()
        assert d_ar["prediction_mode"] == "next_word"
        assert d_ar["target_language"] == "ar"
        assert len(d_ar["suggestions"]) == 4

        # Mixed Arabic-English code-switching
        r_mix = client.post(
            "/api/v1/predict",
            json={"text": "عندي ميعاد مع ال doc", "max_suggestions": 4},
        )
        assert r_mix.status_code == 200
        d_mix = r_mix.json()
        assert d_mix["detected_language"] == "mixed"
        assert d_mix["target_language"] == "en"
        assert d_mix["suggestions"][0]["text"] == "doctor"


def test_personalization_crud_and_validation_errors() -> None:
    with _make_test_client() as client:
        # Invalid user_id with path-traversal characters rejected with 422
        bad = client.post(
            "/api/v1/predict",
            json={"text": "Hello ", "user_id": "../bad/id"},
        )
        assert bad.status_code == 422

        # Learn + Export + Delete + Verify isolation
        learn = client.post(
            "/api/v1/personalization/learn",
            json={
                "user_id": "patient_42",
                "text": "أريد عصير رمان بارد",
                "selected_suggestion": True,
            },
        )
        assert learn.status_code == 200
        assert learn.json()["tokens_learned"] == 4

        snap_res = client.get("/api/v1/personalization/patient_42")
        assert snap_res.status_code == 200
        snap = snap_res.json()
        assert "رمان" in snap["unigram_counts"]

        # Import into another isolated user via PUT
        snap["user_id"] = "patient_clone"
        put_res = client.put("/api/v1/personalization/patient_clone", json=snap)
        assert put_res.status_code == 200

        pred_clone = client.post(
            "/api/v1/predict",
            json={"text": "أريد عصير رم", "user_id": "patient_clone"},
        )
        assert "رمان" in [s["text"] for s in pred_clone.json()["suggestions"]]

        # Delete profile
        del_res = client.delete("/api/v1/personalization/patient_42")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
