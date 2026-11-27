"""RFP durable worker: python -m scripts.rfp_worker [--once].

Run a single worker per RFP project root. Jobs never submit proposals.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.rfp_api import JobStore, Settings


def run_job(settings: Settings, request, timeout: int = 1800) -> tuple[bool, dict, str | None]:
    cmd = [sys.executable, "-m", "scripts.rfp_orchestrator", "--publication", request.publication_number,
           "--lots", *request.lots, "--project-root", str(settings.root), "--format", request.output_format,
           "--model", request.model, "--timeout", str(min(timeout, 1800))]
    if request.inspect_only:
        cmd.append("--inspect-only")
    if request.proposal_llm:
        cmd.append("--proposal-llm")
    if request.refresh_go:
        cmd.append("--refresh-go")
    report = settings.root / "data" / "agent_outputs" / request.publication_number / "orchestration" / "latest_run.json"
    before_mtime = report.stat().st_mtime_ns if report.is_file() else None
    try:
        result = subprocess.run(cmd, cwd=settings.root, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return False, {"submission_authorized": False}, "Workflow timeout"
    except OSError as exc:
        return False, {"submission_authorized": False}, f"Worker command failed: {type(exc).__name__}"
    # The orchestrator reports its status via JSON, and is the source of truth.
    fresh = report.is_file() and (before_mtime is None or report.stat().st_mtime_ns != before_mtime)
    try:
        data = json.loads(report.read_text(encoding="utf-8")) if fresh else {}
    except (OSError, ValueError):
        data = {}
    allowed = {'INSPECTED_ONLY', 'INTERNAL_DRAFTS_READY_FOR_REVIEW'}
    success = result.returncode == 0 and data.get('status') in allowed and data.get('submission_authorized') is False
    safe_result = {"status": data.get('status', 'FAILED'), "publication_number": request.publication_number,
                   "lots": request.lots, "submission_authorized": False,
                   "orchestrator_run_id": data.get('run_id'), "exit_code": result.returncode}
    return success, safe_result, None if success else "Orchestrator execution failed; inspect server-side logs"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    if args.poll <= 0 or args.timeout < 1:
        parser.error("Invalid poll/timeout")
    settings = Settings()
    store = JobStore(settings.db_path)
    # Avoid unsafe auto-recovery: an interrupted RUNNING job is failed on startup.
    count = store.recover_interrupted()
    if count:
        print(f"Marked {count} interrupted jobs FAILED", flush=True)
    while True:
        job = store.claim()
        if job is None:
            if args.once:
                return 0
            time.sleep(args.poll)
            continue
        run_id, request = job
        try:
            ok, result, error = run_job(settings, request, args.timeout)
            store.finish(run_id, ok, result, error)
            print(f"{run_id}: {'SUCCEEDED' if ok else 'FAILED'}", flush=True)
        except Exception as exc:
            store.finish(run_id, False, {"submission_authorized": False}, f"{type(exc).__name__}: {str(exc)[:200]}")
        if args.once:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
