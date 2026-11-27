
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from scripts.rfp_api import Settings, validate_token

PUB = re.compile(r"^[0-9]{4,12}-[0-9]{4}$")
LOT = re.compile(r"^LOT-[A-Za-z0-9_-]{1,32}$")
RUN_ID = re.compile(r"^[a-f0-9]{32}$")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    publication_number: str
    lot_id: str
    question: str = Field(min_length=3, max_length=2000)
    model: Literal["qwen3:8b"] = "qwen3:8b"
    max_calls: int = Field(default=6, ge=1, le=8)

    @field_validator("publication_number")
    @classmethod
    def valid_publication(cls, v: str) -> str:
        if not PUB.fullmatch(v):
            raise ValueError("Invalid publication")
        return v

    @field_validator("lot_id")
    @classmethod
    def valid_lot(cls, v: str) -> str:
        if not LOT.fullmatch(v):
            raise ValueError("Invalid lot")
        return v


class ResearchStore:
    """Dedicated SQLite queue; does not change the existing workflow jobs table."""
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS research_jobs (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('QUEUED','RUNNING','SUCCEEDED','FAILED')),
                request_json TEXT NOT NULL,
                result_json TEXT,
                error TEXT,
                attempts INTEGER NOT NULL DEFAULT 0
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS research_jobs_status_created ON research_jobs(status,created_at)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def public(row) -> dict:
        return {
            "run_id": row["id"], "status": row["status"], "created_at": row["created_at"],
            "updated_at": row["updated_at"], "request": json.loads(row["request_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": row["error"], "attempts": row["attempts"], "submission_authorized": False,
        }

    def get(self, run_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM research_jobs WHERE id=?", (run_id,)).fetchone()
        return self.public(row) if row else None

    def enqueue(self, request: ResearchRequest, max_pending: int) -> dict:
        run_id, t = uuid.uuid4().hex, utc()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                count = db.execute("SELECT COUNT(*) FROM research_jobs WHERE status IN ('QUEUED','RUNNING')").fetchone()[0]
                if count >= max_pending:
                    raise HTTPException(429, "Research queue full")
                db.execute("INSERT INTO research_jobs(id,created_at,updated_at,status,request_json) VALUES(?,?,?,?,?)",
                           (run_id, t, t, "QUEUED", request.model_dump_json()))
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return self.get(run_id)

    def claim(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT id,request_json FROM research_jobs WHERE status='QUEUED' ORDER BY created_at,id LIMIT 1").fetchone()
                if row is None:
                    db.execute("COMMIT")
                    return None
                db.execute("UPDATE research_jobs SET status='RUNNING', updated_at=?,attempts=attempts+1 WHERE id=?",
                           (utc(), row["id"]))
                db.execute("COMMIT")
                return row["id"], ResearchRequest.model_validate_json(row["request_json"])
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def finish(self, run_id: str, success: bool, result: dict | None, error: str | None = None):
        with self.connect() as db:
            db.execute("UPDATE research_jobs SET status=?,updated_at=?,result_json=?,error=? WHERE id=? AND status='RUNNING'",
                       ("SUCCEEDED" if success else "FAILED", utc(), json.dumps(result, ensure_ascii=False) if result else None,
                        (error or "")[:300] if error else None, run_id))

    def fail_interrupted(self):
        # One research worker only. Interrupted jobs are not replayed automatically.
        with self.connect() as db:
            return db.execute("UPDATE research_jobs SET status='FAILED',updated_at=?,error=? WHERE status='RUNNING'",
                              (utc(), "Research worker interrupted; manual retry required")).rowcount


def add_research_routes(app, settings: Settings, auth) -> None:
    """Attach only two authenticated endpoints to an already configured FastAPI app."""
    store = ResearchStore(settings.db_path)
    router = APIRouter(dependencies=[Depends(auth)])

    @router.post('/research', status_code=202)
    def create_research(payload: ResearchRequest):
        return store.enqueue(payload, min(settings.max_queued, 30))

    @router.get('/research/{run_id}')
    def read_research(run_id: str):
        if not RUN_ID.fullmatch(run_id):
            raise HTTPException(422, 'Invalid run identifier')
        job = store.get(run_id)
        if job is None:
            raise HTTPException(404, 'Unknown research job')
        return job

    app.include_router(router)
