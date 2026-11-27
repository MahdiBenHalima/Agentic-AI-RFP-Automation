"""Tender Intelligence — read-only evidence API + persistent workflow queue.

Security: token authentication; local-only defaults; no submissions; no arbitrary
path or command; persisted SQLite jobs; dedicated worker process.
Requires: fastapi, uvicorn, pydantic v2. Runtime: Python 3.12+.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

SAFE_PUBLICATION = re.compile(r"^[0-9]{4,12}-[0-9]{4}$")
SAFE_LOT = re.compile(r"^LOT-[A-Za-z0-9_-]{1,32}$")
SAFE_ID = re.compile(r"^[a-f0-9]{32}$")
MAX_REPORT_BYTES = 12 * 1024 * 1024
RESULT_RELATIVE = {
    "rfp": "v4/report.json",
    "matching": "matching/lot_scope_diagnostic.json",
    "matching_audit": "matching/lot_scope_diagnostic_audited.json",
    "go_no_go": "matching/go_no_go_decisions.json",
    "orchestration": "orchestration/latest_run.json",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_pub(value: str) -> str:
    if not SAFE_PUBLICATION.fullmatch(value):
        raise HTTPException(422, "Invalid publication number")
    return value


def safe_lot(value: str) -> str:
    if not SAFE_LOT.fullmatch(value):
        raise HTTPException(422, "Invalid lot identifier")
    return value


def safe_id(value: str) -> str:
    if not SAFE_ID.fullmatch(value):
        raise HTTPException(422, "Invalid run identifier")
    return value


class Settings:
    def __init__(self, root: Path | None = None, db_path: Path | None = None, token: str | None = None):
        self.root = Path(root or os.environ.get("RFP_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
        self.db_path = Path(db_path or os.environ.get("RFP_API_DB", self.root / "data" / "api" / "jobs.sqlite3")).resolve()
        self.token = token if token is not None else os.environ.get("RFP_API_TOKEN", "")
        if len(self.token) < 24:
            raise RuntimeError("Set RFP_API_TOKEN to a random secret of at least 24 characters")
        self.max_queued = int(os.environ.get("RFP_API_MAX_QUEUED", "30"))
        if self.max_queued < 1:
            raise RuntimeError("RFP_API_MAX_QUEUED must be positive")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


class WorkflowCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    publication_number: str
    lots: list[str] = Field(min_length=1, max_length=12)
    inspect_only: bool = False
    proposal_llm: bool = False
    refresh_go: bool = False
    output_format: Literal["json", "md", "docx", "pdf", "all"] = "all"
    model: Literal["qwen3:8b"] = "qwen3:8b"

    @field_validator("publication_number")
    @classmethod
    def valid_pub(cls, value: str) -> str:
        if not SAFE_PUBLICATION.fullmatch(value):
            raise ValueError("Invalid publication number")
        return value

    @field_validator("lots")
    @classmethod
    def valid_lots(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values) or any(not SAFE_LOT.fullmatch(v) for v in values):
            raise ValueError("Invalid or duplicate lot IDs")
        return values


class JobStore:
    def __init__(self, path: Path):
        self.path = path
        self._init()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        try:
            yield db
        finally:
            db.close()

    def _init(self) -> None:
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('QUEUED','RUNNING','SUCCEEDED','FAILED')),
                request_json TEXT NOT NULL, result_json TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 0
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status, created_at)")

    def enqueue(self, request: WorkflowCreate, max_queued: int) -> dict:
        run_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                count = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('QUEUED','RUNNING')").fetchone()[0]
                if count >= max_queued:
                    db.execute("ROLLBACK")
                    raise HTTPException(429, "Workflow queue is full")
                t = now()
                db.execute("INSERT INTO jobs(id,created_at,updated_at,status,request_json) VALUES(?,?,?,?,?)",
                           (run_id, t, t, "QUEUED", request.model_dump_json()))
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return self.get(run_id)

    def get(self, run_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (run_id,)).fetchone()
        return self.public_job(dict(row)) if row else None

    @staticmethod
    def public_job(row: dict) -> dict:
        return {"run_id": row["id"], "status": row["status"], "created_at": row["created_at"],
                "updated_at": row["updated_at"], "request": json.loads(row["request_json"]),
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "error": row["error"], "attempts": row["attempts"], "submission_authorized": False}

    def claim(self) -> tuple[str, WorkflowCreate] | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT id, request_json FROM jobs WHERE status='QUEUED' ORDER BY created_at,id LIMIT 1").fetchone()
                if row is None:
                    db.execute("COMMIT")
                    return None
                db.execute("UPDATE jobs SET status='RUNNING', updated_at=?, attempts=attempts+1 WHERE id=?",
                           (now(), row["id"]))
                db.execute("COMMIT")
                return row["id"], WorkflowCreate.model_validate_json(row["request_json"])
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def finish(self, run_id: str, succeeded: bool, result: dict | None, error: str | None = None) -> None:
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?, updated_at=?, result_json=?, error=? WHERE id=? AND status='RUNNING'",
                       ("SUCCEEDED" if succeeded else "FAILED", now(), json.dumps(result, ensure_ascii=False) if result else None,
                        (error or "")[:1000] if error else None, run_id))

    def recover_interrupted(self) -> int:
        # Only call on worker startup when no other worker owns RUNNING jobs.
        with self.connect() as db:
            cursor = db.execute("UPDATE jobs SET status='FAILED',updated_at=?,error=? WHERE status='RUNNING'",
                                (now(), "Worker interrupted; manual requeue required"))
            return cursor.rowcount


def safe_read(root: Path, publication: str, relative: str) -> dict:
    safe_pub(publication)
    base = (root / "data" / "agent_outputs" / publication).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise HTTPException(404, "Report not found")
    try:
        if path.stat().st_size > MAX_REPORT_BYTES:
            raise HTTPException(413, "Report too large")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeError):
        raise HTTPException(503, "Report unreadable") from None
    if not isinstance(data, dict) or data.get("publication_number") not in (None, publication):
        raise HTTPException(409, "Report publication mismatch")
    return data


def validate_token(provided: str | None, secret: str) -> None:
    if not provided or not hmac.compare_digest(provided, secret):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API token", headers={"WWW-Authenticate": "Bearer"})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    store = JobStore(settings.db_path)
    app = FastAPI(title="Tender Intelligence API", version="1.0.0",
                  description="Internal read/report API and durable workflow queue. No submission endpoints.")
    app.state.settings = settings
    app.state.store = store

    def auth(authorization: Annotated[str | None, Header()] = None):
        bearer, _, provided = (authorization or "").partition(" ")
        if bearer.lower() != "bearer":
            raise HTTPException(401, "Bearer token required", headers={"WWW-Authenticate": "Bearer"})
        validate_token(provided, settings.token)

    Secure = Annotated[None, Depends(auth)]

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "rfp-api", "submission_authorized": False}

    @app.get("/ready", dependencies=[Depends(auth)])
    def ready():
        try:
            with store.connect() as db:
                db.execute("SELECT 1").fetchone()
        except sqlite3.Error:
            raise HTTPException(503, "Job store unavailable") from None
        return {"status": "ready"}

    @app.get("/tenders/{publication}/summary", dependencies=[Depends(auth)])
    def summary(publication: str):
        safe_pub(publication)
        data = safe_read(settings.root, publication, RESULT_RELATIVE["rfp"])
        return {"publication_number": publication, "total_chunks": data.get("total_chunks"),
                "processed_chunks": data.get("processed_chunks"),
                "document_traversal_complete": data.get("document_traversal_complete") is True,
                "rfp_analysis_complete": data.get("rfp_analysis_complete") is True,
                "requirements_count": len(data.get("requirements", [])),
                "submission_authorized": False}

    @app.get("/tenders/{publication}/reports/{kind}", dependencies=[Depends(auth)])
    def report(publication: str, kind: Literal["rfp", "matching", "matching_audit", "go_no_go", "orchestration"]):
        return safe_read(settings.root, publication, RESULT_RELATIVE[kind])

    @app.get("/tenders/{publication}/requirements", dependencies=[Depends(auth)])
    def requirements(publication: str, lot: str | None = Query(default=None), limit: int = Query(50, ge=1, le=200),
                     offset: int = Query(0, ge=0)):
        if lot is not None:
            safe_lot(lot)
        data = safe_read(settings.root, publication, RESULT_RELATIVE["rfp"])
        rows = data.get("requirements", [])
        if not isinstance(rows, list):
            raise HTTPException(503, "Invalid report structure")
        rows = [x for x in rows if isinstance(x, dict) and (lot is None or lot in x.get("lot_ids", []))]
        return {"publication_number": publication, "lot_id": lot, "total": len(rows),
                "offset": offset, "limit": limit, "items": rows[offset:offset+limit],
                "rfp_analysis_complete": data.get("rfp_analysis_complete") is True,
                "submission_authorized": False}

    @app.get("/tenders/{publication}/decisions", dependencies=[Depends(auth)])
    def decisions(publication: str):
        data = safe_read(settings.root, publication, RESULT_RELATIVE["go_no_go"])
        return {"publication_number": publication, "results": data.get("results", []),
                "submission_authorized": False}

    @app.get("/tenders/{publication}/proposals/{lot}", dependencies=[Depends(auth)])
    def proposal(publication: str, lot: str):
        safe_lot(lot)
        data = safe_read(settings.root, publication, f"proposals/{lot}/proposal_agent_report.json")
        return {"publication_number": publication, "lot_id": lot, "report": data,
                "submission_authorized": False}

    @app.post("/workflows", status_code=202, dependencies=[Depends(auth)])
    def launch(payload: WorkflowCreate):
        job = store.enqueue(payload, settings.max_queued)
        return job

    @app.get("/workflows/{run_id}", dependencies=[Depends(auth)])
    def workflow(run_id: str):
        safe_id(run_id)
        job = store.get(run_id)
        if job is None:
            raise HTTPException(404, "Unknown workflow")
        return job

    # Dedicated read-only Tool Calling research queue. Existing workflow routes remain unchanged.
    from scripts.rfp_research_api import add_research_routes
    add_research_routes(app, settings, auth)
    return app


# Load via uvicorn scripts.rfp_api:app; no insecure fallback token.
# Setting the token before importing is mandatory; use factory below for testing.
def _make_default_app():
    return create_app()


class _LazyApp:
    """ASGI wrapper deferring environment validation until server initialization."""
    def __init__(self):
        self._app = None
    async def __call__(self, scope, receive, send):
        if self._app is None:
            self._app = _make_default_app()
        await self._app(scope, receive, send)

app = _LazyApp()
