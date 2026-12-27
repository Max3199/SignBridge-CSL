"""
SQLite 持久化存储模块：保存手语翻译历史记录与自定义少样本注册手势（完整 CRUD + 导出）。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "signbridge.db"


class SignBridgeDB:
    """Lightweight SQLite persistence layer for SignBridge CSL."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    glosses_json TEXT NOT NULL,
                    translation TEXT NOT NULL,
                    grammar_notes TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_signs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sign_id TEXT UNIQUE NOT NULL,
                    gloss TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    hand_mode TEXT NOT NULL DEFAULT 'single',
                    samples_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(custom_signs)").fetchall()}
            if "hand_mode" not in cols:
                conn.execute("ALTER TABLE custom_signs ADD COLUMN hand_mode TEXT NOT NULL DEFAULT 'single'")
            conn.commit()

    def add_history(
        self,
        glosses: list[str],
        translation: str,
        grammar_notes: str,
        confidence: float,
    ) -> int:
        now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO translation_history (glosses_json, translation, grammar_notes, confidence, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (json.dumps(glosses, ensure_ascii=False), translation, grammar_notes, float(confidence), now),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, glosses_json, translation, grammar_notes, confidence, created_at
                FROM translation_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            items.append({
                "id": r["id"],
                "glosses": json.loads(r["glosses_json"]),
                "translation": r["translation"],
                "grammar_notes": r["grammar_notes"],
                "confidence": round(float(r["confidence"]), 4),
                "created_at": r["created_at"],
            })
        return items

    def clear_history(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM translation_history")
            conn.commit()

    def upsert_custom_sign(
        self,
        sign_id: str,
        gloss: str,
        category: str,
        landmarks_samples: list[Any],
        hand_mode: str = "single",
    ) -> None:
        now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        samples_json = json.dumps(landmarks_samples, ensure_ascii=False)
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO custom_signs (sign_id, gloss, category, hand_mode, samples_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(gloss) DO UPDATE SET
                    category = excluded.category,
                    hand_mode = excluded.hand_mode,
                    samples_json = excluded.samples_json,
                    created_at = excluded.created_at
                """,
                (sign_id, gloss, category, hand_mode, samples_json, now),
            )
            conn.commit()

    def list_custom_signs(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT sign_id, gloss, category, hand_mode, samples_json, created_at FROM custom_signs ORDER BY id ASC"
            ).fetchall()
        return [
            {
                "sign_id": r["sign_id"],
                "gloss": r["gloss"],
                "category": r["category"],
                "hand_mode": r["hand_mode"] or "single",
                "landmarks_samples": json.loads(r["samples_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_custom_sign(self, sign_id_or_gloss: str) -> dict[str, Any] | None:
        """Delete a custom sign by sign_id or gloss and return its metadata if found."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT sign_id, gloss, hand_mode FROM custom_signs WHERE sign_id = ? OR gloss = ? LIMIT 1",
                (sign_id_or_gloss, sign_id_or_gloss),
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM custom_signs WHERE sign_id = ?", (row["sign_id"],))
            conn.commit()
            return {
                "sign_id": row["sign_id"],
                "gloss": row["gloss"],
                "hand_mode": row["hand_mode"] or "single",
            }
