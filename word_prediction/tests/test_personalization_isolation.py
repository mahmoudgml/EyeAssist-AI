"""Tests verifying strict per-patient personalization isolation, SQLite persistence, and .NET snapshot sync."""

from __future__ import annotations

from pathlib import Path

from eye_assist_prediction.core.predictor import WordPredictor
from eye_assist_prediction.core.schemas import LearnEventRequest, PredictRequest
from eye_assist_prediction.models.lexical_engine import (
    BilingualLexicalEngine,
    BuiltInLexiconProvider,
)
from eye_assist_prediction.personalization.store import SQLitePersonalizationStore


def test_strict_patient_data_isolation_and_sqlite_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "patients.sqlite3"
    store = SQLitePersonalizationStore(db_file)
    lex = BilingualLexicalEngine(provider=BuiltInLexiconProvider())
    pred = WordPredictor(lexical=lex, neural_lm=None, personalization=store)

    # Patient A repeatedly asks for caregiver 'Mariam' and 'سلمى'
    for _ in range(3):
        pred.learn(
            LearnEventRequest(
                user_id="patient_A",
                text="Please call Nurse Mariam",
                selected_suggestion=True,
            )
        )
        pred.learn(
            LearnEventRequest(
                user_id="patient_A",
                text="ممكن تنادي الممرضة سلمى",
                selected_suggestion=True,
            )
        )

    # Patient A sees their personal proper nouns in Top-4
    resp_a_en = pred.predict(PredictRequest(text="Please call Nurse ", user_id="patient_A"))
    assert "Mariam" in [s.text for s in resp_a_en.suggestions]

    resp_a_ar = pred.predict(PredictRequest(text="ممكن تنادي الممرضة ", user_id="patient_A"))
    assert "سلمى" in [s.text for s in resp_a_ar.suggestions]

    # Patient B MUST NEVER see Patient A's personal names!
    resp_b_en = pred.predict(PredictRequest(text="Please call Nurse ", user_id="patient_B"))
    assert "Mariam" not in [s.text for s in resp_b_en.suggestions]

    resp_b_ar = pred.predict(PredictRequest(text="ممكن تنادي الممرضة ", user_id="patient_B"))
    assert "سلمى" not in [s.text for s in resp_b_ar.suggestions]

    # Simulate server restart + .NET Backend snapshot export/import/delete lifecycle
    reloaded_store = SQLitePersonalizationStore(db_file)
    snap = reloaded_store.export_snapshot("patient_A")
    assert snap.total_events == 6
    assert "Mariam" in snap.unigram_counts

    # Hydrate into a fresh store (simulating .NET Backend pushing saved JSON on session start)
    fresh_db = tmp_path / "hydrated.sqlite3"
    hydrated_store = SQLitePersonalizationStore(fresh_db)
    hydrated_store.import_snapshot(snap.model_copy(update={"user_id": "patient_restored"}))
    pred2 = WordPredictor(lexical=lex, neural_lm=None, personalization=hydrated_store)
    restored_resp = pred2.predict(PredictRequest(text="Please call Nurse ", user_id="patient_restored"))
    assert "Mariam" in [s.text for s in restored_resp.suggestions]

    # Clear user profile completely
    assert hydrated_store.clear_user("patient_restored") is True
    cleared_resp = pred2.predict(PredictRequest(text="Please call Nurse ", user_id="patient_restored"))
    assert "Mariam" not in [s.text for s in cleared_resp.suggestions]
