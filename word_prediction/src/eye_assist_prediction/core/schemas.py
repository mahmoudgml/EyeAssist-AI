"""Core domain models and contracts for EyeAssist Word Prediction (independent of FastAPI)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LanguageCode(StrEnum):
    """Supported language codes and automatic detection selector."""

    AUTO = "auto"
    ARABIC = "ar"
    ENGLISH = "en"
    MIXED = "mixed"


class PredictionMode(StrEnum):
    """Operational mode inferred from text and cursor position."""

    EMPTY = "empty"
    NEXT_WORD = "next_word"
    PREFIX_COMPLETION = "prefix_completion"


class SuggestionKind(StrEnum):
    """Type of keyboard suggestion."""

    NEXT_WORD = "next_word"
    COMPLETION = "completion"
    STARTER = "starter"
    PERSONALIZED = "personalized"


class SuggestionItem(BaseModel):
    """Single word suggestion returned to the virtual keyboard."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(..., description="Display word shown on the suggestion tile.")
    insert_text: str = Field(
        ...,
        description="Exact text to insert after replacing `replace_length` characters before cursor.",
    )
    replace_length: int = Field(
        default=0,
        ge=0,
        description="Number of active-prefix characters immediately before cursor to replace.",
    )
    kind: SuggestionKind = Field(..., description="Whether item is a completion, next word, starter, or personalized.")
    language: Literal["ar", "en"] = Field(..., description="Script/language of this suggested word.")
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized ranking confidence score in [0.0, 1.0].")
    source: str = Field(..., description="Originating signal (e.g., hybrid_lm, aac_prior, lexical_prefix, user_history).")


class PredictRequest(BaseModel):
    """Input payload for generating context-aware keyboard suggestions."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        default="",
        max_length=2000,
        description="Current text in the patient's composition buffer.",
    )
    cursor_position: int | None = Field(
        default=None,
        ge=0,
        description="Optional cursor character index (defaults to end of `text`).",
    )
    max_suggestions: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Number of suggestions to return (default 4 for EyeAssist gaze bar).",
    )
    language_hint: LanguageCode = Field(
        default=LanguageCode.AUTO,
        description="Optional active keyboard language hint ('auto', 'ar', or 'en').",
    )
    user_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional isolated patient identifier for personalized ranking.",
    )

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        allowed = all(ch.isalnum() or ch in ("_", "-", ".") for ch in cleaned)
        if not allowed:
            raise ValueError("user_id may only contain alphanumeric characters, '_', '-', or '.'.")
        return cleaned


class PredictResponse(BaseModel):
    """Structured prediction response consumed by Flutter or the .NET Backend."""

    suggestions: list[SuggestionItem]
    detected_language: LanguageCode
    target_language: Literal["ar", "en"]
    prediction_mode: PredictionMode
    active_prefix: str
    latency_ms: float
    model_id: str
    fallback_used: bool = False


class LearnEventRequest(BaseModel):
    """Input payload for recording a patient's committed word or spoken sentence."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1, max_length=2000, description="Committed word or spoken sentence.")
    language: LanguageCode = Field(default=LanguageCode.AUTO)
    selected_suggestion: bool = Field(
        default=False,
        description="True if this event came from tapping a suggestion tile.",
    )

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not all(ch.isalnum() or ch in ("_", "-", ".") for ch in cleaned):
            raise ValueError("user_id must be a non-empty slug (alphanumeric, '_', '-', '.').")
        return cleaned


class PersonalizationSnapshot(BaseModel):
    """Portable JSON representation of a single patient's isolated language profile (.NET-ready)."""

    user_id: str
    unigram_counts: dict[str, int] = Field(default_factory=dict)
    bigram_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    trigram_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    total_events: int = 0
    updated_at_iso: str | None = None


class HealthStatus(BaseModel):
    """Health and readiness telemetry for local verification and DevOps probes."""

    status: Literal["ok", "degraded"]
    ready: bool
    model_id: str
    neural_loaded: bool
    lexical_backend: str
    supported_languages: list[str]
    uptime_seconds: float
