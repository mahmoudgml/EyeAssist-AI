"""FastAPI REST API exposing EyeAssist Phase 2 Word Prediction & Isolated Personalization.

Strictly decoupled from model internals: delegates all prediction and personalization logic
to `eye_assist_prediction.core.predictor.WordPredictor`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..core.predictor import WordPredictor
from ..core.schemas import (
    HealthStatus,
    LearnEventRequest,
    PersonalizationSnapshot,
    PredictRequest,
    PredictResponse,
)
from ..models.registry import build_predictor


class LearnEventResponse(BaseModel):
    user_id: str
    tokens_learned: int = Field(..., ge=0)
    status: str = "recorded"


class DeleteProfileResponse(BaseModel):
    user_id: str
    deleted: bool


def _validate_path_user_id(user_id: str) -> str:
    cleaned = user_id.strip()
    if not cleaned or len(cleaned) > 128 or not all(
        ch.isalnum() or ch in ("_", "-", ".") for ch in cleaned
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="user_id must be 1..128 characters containing only alphanumeric, '_', '-', or '.'.",
        )
    return cleaned


def get_predictor(request: Request) -> WordPredictor:
    pred: WordPredictor | None = getattr(request.app.state, "predictor", None)
    if pred is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction engine is not initialized yet.",
        )
    return pred


PredictorDep = Annotated[WordPredictor, Depends(get_predictor)]



def create_app(predictor: WordPredictor | None = None) -> FastAPI:
    """Create a configured FastAPI application (supports injecting a pre-built predictor for tests)."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        owns_predictor = predictor is None
        active = predictor if predictor is not None else build_predictor()
        fastapi_app.state.predictor = active
        try:
            yield
        finally:
            if owns_predictor and active.neural_lm is not None:
                active.neural_lm.close()

    fastapi_app = FastAPI(
        title="EyeAssist Phase 2 — Bilingual AAC Word Prediction API",
        version="0.1.0",
        description=(
            "Local, privacy-preserving Arabic & English context-aware word completion and "
            "next-word prediction REST service for EyeAssist Patient Mode (consumed by Flutter "
            "and/or the .NET Backend)."
        ),
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @fastapi_app.get(
        "/api/v1/health",
        response_model=HealthStatus,
        tags=["System"],
        summary="Check service readiness, active model profile, and supported languages.",
    )
    def health_check(pred: PredictorDep) -> HealthStatus:
        return pred.health()

    @fastapi_app.post(
        "/api/v1/predict",
        response_model=PredictResponse,
        tags=["Prediction"],
        summary="Generate top-K (default 4) context-aware completions or next-word predictions.",
        openapi_extra={
            "requestBody": {
                "content": {
                    "application/json": {
                        "examples": {
                            "arabic_next_word": {
                                "summary": "Arabic AAC next-word prediction",
                                "value": {
                                    "text": "لو سمحت أنا محتاج ",
                                    "max_suggestions": 4,
                                    "language_hint": "auto",
                                    "user_id": "patient_01",
                                },
                            },
                            "english_prefix": {
                                "summary": "English context-aware prefix completion",
                                "value": {
                                    "text": "I am very th",
                                    "max_suggestions": 4,
                                    "language_hint": "en",
                                    "user_id": "patient_01",
                                },
                            },
                            "mixed_code_switching": {
                                "summary": "Mixed Arabic-English code-switching",
                                "value": {
                                    "text": "عندي ميعاد مع ال doc",
                                    "max_suggestions": 4,
                                    "language_hint": "auto",
                                },
                            },
                        }
                    }
                }
            }
        },
    )
    def predict_words(payload: PredictRequest, pred: PredictorDep) -> PredictResponse:
        return pred.predict(payload)

    @fastapi_app.post(
        "/api/v1/personalization/learn",
        response_model=LearnEventResponse,
        tags=["Personalization"],
        summary="Record a committed word or spoken sentence into a patient's isolated profile.",
    )
    def learn_user_text(payload: LearnEventRequest, pred: PredictorDep) -> LearnEventResponse:
        learned = pred.learn(payload)
        return LearnEventResponse(user_id=payload.user_id, tokens_learned=learned)

    @fastapi_app.get(
        "/api/v1/personalization/{user_id}",
        response_model=PersonalizationSnapshot,
        tags=["Personalization"],
        summary="Export a patient's isolated personalization snapshot (for .NET Backend persistence).",
    )
    def export_profile(
        user_id: Annotated[str, Path(description="Isolated patient identifier")],
        pred: PredictorDep,
    ) -> PersonalizationSnapshot:
        uid = _validate_path_user_id(user_id)
        return pred.export_user_profile(uid)

    @fastapi_app.put(
        "/api/v1/personalization/{user_id}",
        response_model=PersonalizationSnapshot,
        tags=["Personalization"],
        summary="Import/hydrate a patient's isolated personalization snapshot (from .NET Backend).",
    )
    def import_profile(
        user_id: Annotated[str, Path(description="Isolated patient identifier")],
        snapshot: PersonalizationSnapshot,
        pred: PredictorDep,
    ) -> PersonalizationSnapshot:
        uid = _validate_path_user_id(user_id)
        if snapshot.user_id != uid:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Path user_id must match snapshot.user_id.",
            )
        pred.import_user_profile(snapshot)
        return pred.export_user_profile(uid)

    @fastapi_app.delete(
        "/api/v1/personalization/{user_id}",
        response_model=DeleteProfileResponse,
        tags=["Personalization"],
        summary="Delete all learned personalization counts for a single patient.",
    )
    def delete_profile(
        user_id: Annotated[str, Path(description="Isolated patient identifier")],
        pred: PredictorDep,
    ) -> DeleteProfileResponse:
        uid = _validate_path_user_id(user_id)
        deleted = pred.clear_user_profile(uid)
        return DeleteProfileResponse(user_id=uid, deleted=deleted)

    return fastapi_app


app = create_app()
