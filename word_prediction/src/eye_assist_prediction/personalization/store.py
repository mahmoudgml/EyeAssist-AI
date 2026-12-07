"""Isolated per-patient personalization store (Local SQLite & In-Memory + .NET Sync Ready).

Guarantees:
  - Strict tenant isolation by `user_id` (Patient A's words NEVER leak into Patient B's scores).
  - Stores aggregated word/bigram/trigram counts (not raw timestamped conversation transcripts).
  - Clean `PersonalizationStore` interface with `export_snapshot` / `import_snapshot` / `clear_user`
    so the .NET Backend can persist or hydrate patient profiles externally later.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ..core.schemas import PersonalizationSnapshot
from ..core.text_processing import (
    contains_arabic,
    contains_latin,
    normalize_lookup_key,
    tokenize_words,
)
from ..models.aac_lexicon import SUPPRESSED_TOKENS


class PersonalizationStore(ABC):
    """Abstract repository interface for isolated per-patient language adaptation."""

    @abstractmethod
    def learn_text(self, user_id: str, text: str, weight: int = 1) -> int: ...

    @abstractmethod
    def score_candidates(
        self,
        user_id: str,
        context_tokens: list[str],
        active_prefix: str,
        target_lang: str,
    ) -> dict[str, float]: ...

    @abstractmethod
    def export_snapshot(self, user_id: str) -> PersonalizationSnapshot: ...

    @abstractmethod
    def import_snapshot(self, snapshot: PersonalizationSnapshot) -> None: ...

    @abstractmethod
    def clear_user(self, user_id: str) -> bool: ...


def _score_from_snapshot(
    snap: PersonalizationSnapshot,
    context_tokens: list[str],
    active_prefix: str,
    target_lang: str,
) -> dict[str, float]:
    """Compute normalized [0.0 .. 1.0] personal preference scores for candidate surface words."""
    if snap.total_events <= 0 and not snap.unigram_counts:
        return {}

    npref = normalize_lookup_key(active_prefix, target_lang) if active_prefix else ""
    norm_ctx = [normalize_lookup_key(t) for t in context_tokens]

    scores: dict[str, float] = defaultdict(float)

    def matches_filter(word: str) -> bool:
        w_lang = "ar" if contains_arabic(word) else ("en" if contains_latin(word) else "")
        if w_lang != target_lang:
            return False
        if not npref:
            return True
        nkey = normalize_lookup_key(word, target_lang)
        return nkey.startswith(npref)

    # 1. Trigram context match (strongest personal phrase signal)
    if len(norm_ctx) >= 2:
        tri_key = f"{norm_ctx[-2]}|{norm_ctx[-1]}"
        tri_map = snap.trigram_counts.get(tri_key, {})
        tri_total = sum(tri_map.values())
        if tri_total > 0:
            for word, cnt in tri_map.items():
                if matches_filter(word):
                    scores[word] += 0.70 * (cnt / tri_total) * min(1.0, math.log1p(cnt) / 1.5)

    # 2. Bigram context match
    if len(norm_ctx) >= 1:
        bi_key = norm_ctx[-1]
        bi_map = snap.bigram_counts.get(bi_key, {})
        bi_total = sum(bi_map.values())
        if bi_total > 0:
            for word, cnt in bi_map.items():
                if matches_filter(word):
                    scores[word] += 0.45 * (cnt / bi_total) * min(1.0, math.log1p(cnt) / 1.5)

    # 3. Personal unigram vocabulary (crucial for caregiver/family names & personal nouns!)
    uni_total = max(sum(snap.unigram_counts.values()), 1)
    for word, cnt in snap.unigram_counts.items():
        if matches_filter(word):
            # Stronger boost during prefix completion so personal names surface immediately
            uni_weight = 0.45 if npref else 0.15
            scores[word] += uni_weight * min(1.0, math.log1p(cnt) / math.log1p(min(uni_total, 25)))

    return {w: min(1.0, sc) for w, sc in scores.items() if sc > 0.0}


def _apply_learning_to_snapshot(
    snap: PersonalizationSnapshot, text: str, weight: int = 1
) -> tuple[PersonalizationSnapshot, int]:
    tokens = [
        t
        for t in tokenize_words(text)
        if (contains_arabic(t) or contains_latin(t)) and t.lower() not in SUPPRESSED_TOKENS
    ]
    if not tokens:
        return snap, 0

    uni = dict(snap.unigram_counts)
    bi = {k: dict(v) for k, v in snap.bigram_counts.items()}
    tri = {k: dict(v) for k, v in snap.trigram_counts.items()}

    inc = max(1, int(weight))
    norm_tokens = [normalize_lookup_key(t) for t in tokens]

    for idx, surf in enumerate(tokens):
        clean_surf = surf if contains_arabic(surf) else (surf if surf[0].isupper() else surf.lower())
        uni[clean_surf] = uni.get(clean_surf, 0) + inc
        if idx >= 1:
            bkey = norm_tokens[idx - 1]
            bi.setdefault(bkey, {})
            bi[bkey][clean_surf] = bi[bkey].get(clean_surf, 0) + inc
        if idx >= 2:
            tkey = f"{norm_tokens[idx - 2]}|{norm_tokens[idx - 1]}"
            tri.setdefault(tkey, {})
            tri[tkey][clean_surf] = tri[tkey].get(clean_surf, 0) + inc

    updated = PersonalizationSnapshot(
        user_id=snap.user_id,
        unigram_counts=uni,
        bigram_counts=bi,
        trigram_counts=tri,
        total_events=snap.total_events + 1,
        updated_at_iso=datetime.now(UTC).isoformat(),
    )
    return updated, len(tokens)


class InMemoryPersonalizationStore(PersonalizationStore):
    """Thread-safe in-memory isolated store (ideal for unit tests and stateless benchmarks)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._users: dict[str, PersonalizationSnapshot] = {}

    def learn_text(self, user_id: str, text: str, weight: int = 1) -> int:
        with self._lock:
            snap = self._users.get(user_id) or PersonalizationSnapshot(user_id=user_id)
            updated, count = _apply_learning_to_snapshot(snap, text, weight=weight)
            if count > 0:
                self._users[user_id] = updated
            return count

    def score_candidates(
        self,
        user_id: str,
        context_tokens: list[str],
        active_prefix: str,
        target_lang: str,
    ) -> dict[str, float]:
        with self._lock:
            snap = self._users.get(user_id)
            if snap is None:
                return {}
            return _score_from_snapshot(snap, context_tokens, active_prefix, target_lang)

    def export_snapshot(self, user_id: str) -> PersonalizationSnapshot:
        with self._lock:
            return self._users.get(user_id) or PersonalizationSnapshot(user_id=user_id)

    def import_snapshot(self, snapshot: PersonalizationSnapshot) -> None:
        with self._lock:
            self._users[snapshot.user_id] = snapshot

    def clear_user(self, user_id: str) -> bool:
        with self._lock:
            return self._users.pop(user_id, None) is not None


class SQLitePersonalizationStore(PersonalizationStore):
    """Persistent local SQLite personalization store isolated per `user_id`."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def export_snapshot(self, user_id: str) -> PersonalizationSnapshot:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM user_profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                return PersonalizationSnapshot(user_id=user_id)
            return PersonalizationSnapshot.model_validate_json(row[0])

    def import_snapshot(self, snapshot: PersonalizationSnapshot) -> None:
        now = snapshot.updated_at_iso or datetime.now(UTC).isoformat()
        payload = snapshot.model_copy(update={"updated_at_iso": now}).model_dump_json()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_profiles (user_id, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (snapshot.user_id, payload, now),
            )
            conn.commit()

    def learn_text(self, user_id: str, text: str, weight: int = 1) -> int:
        with self._lock:
            snap = self.export_snapshot(user_id)
            updated, count = _apply_learning_to_snapshot(snap, text, weight=weight)
            if count > 0:
                self.import_snapshot(updated)
            return count

    def score_candidates(
        self,
        user_id: str,
        context_tokens: list[str],
        active_prefix: str,
        target_lang: str,
    ) -> dict[str, float]:
        snap = self.export_snapshot(user_id)
        return _score_from_snapshot(snap, context_tokens, active_prefix, target_lang)

    def clear_user(self, user_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_users(self) -> list[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT user_id FROM user_profiles ORDER BY user_id").fetchall()
            return [str(r[0]) for r in rows]

    def dump_json(self, user_id: str) -> str:
        return json.dumps(self.export_snapshot(user_id).model_dump(), ensure_ascii=False, indent=2)
