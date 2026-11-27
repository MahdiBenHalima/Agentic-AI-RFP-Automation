
"""Tender Intelligence — Research Worker (Step 25).

Standalone worker for read-only LangGraph + Qwen3:8b Tool Calling.

Features:
- Persistent SQLite research queue
- Safe subprocess execution
- Local diagnostic logging
- Structured JSON validation
- Timeout handling
- No approval or submission
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from scripts.rfp_api import Settings
from scripts.rfp_research_api import ResearchRequest, ResearchStore


MAX_OUTPUT_CHARS = 250_000
MAX_ERROR_CHARS = 4_000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_event(level: str, message: str) -> None:
    """Print diagnostic metadata without exposing document contents."""
    print(
        f"[{utc_now()}] [{level}] {message}",
        file=sys.stderr if level == "ERROR" else sys.stdout,
        flush=True,
    )


def failure(message: str):
    """Return a safe failure result."""
    return False, {"submission_authorized": False}, message


def extract_agent_error(stdout: str) -> str:
    """Extract the agent's structured exception type, if available."""
    try:
        data = json.loads(stdout)
    except (TypeError, ValueError):
        return "UnknownError"

    if not isinstance(data, dict):
        return "InvalidFailureResponse"

    error_type = data.get("error_type")

    if isinstance(error_type, str) and error_type.isidentifier():
        return error_type[:100]

    return "UnknownError"


def run_research(
    settings: Settings,
    request: ResearchRequest,
    timeout: int = 900,
):
    """Execute one research request and validate the result."""

    cmd = [
        sys.executable,
        "-m",
        "scripts.rfp_tool_calling",
        "--publication",
        request.publication_number,
        "--lot",
        request.lot_id,
        "--question",
        request.question,
        "--model",
        request.model,
        "--max-calls",
        str(request.max_calls),
        "--output",
        "screen",
    ]

    env = os.environ.copy()

    # The agent returns a structured error_type without printing
    # internal document contents or a potentially sensitive traceback.
    env["RFP_DEBUG"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"

    log_event(
        "INFO",
        (
            "Starting research agent "
            f"publication={request.publication_number} "
            f"lot={request.lot_id} "
            f"model={request.model} "
            f"timeout={timeout}s"
        ),
    )

    started = time.monotonic()

    try:
        process = subprocess.run(
            cmd,
            cwd=settings.root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )

    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - started, 2)

        log_event(
            "ERROR",
            f"Research timeout after {elapsed}s",
        )

        return failure("Research timeout")

    except OSError as exc:
        log_event(
            "ERROR",
            f"Research process unavailable: {type(exc).__name__}",
        )

        return failure("Research process unavailable")

    elapsed = round(time.monotonic() - started, 2)

    log_event(
        "INFO",
        (
            f"Research subprocess finished "
            f"exit_code={process.returncode} "
            f"duration={elapsed}s"
        ),
    )

    # ---------------------------------------------------------
    # 1. SUBPROCESS FAILURE
    # ---------------------------------------------------------

    if process.returncode != 0:
        error_type = extract_agent_error(process.stdout)

        log_event(
            "ERROR",
            (
                f"Research subprocess failed "
                f"exit_code={process.returncode} "
                f"error_type={error_type}"
            ),
        )

        # Keep the public API error generic and safe.
        return failure(
            f"Research agent failed ({error_type})"
        )

    # ---------------------------------------------------------
    # 2. OUTPUT SIZE CHECK
    # ---------------------------------------------------------

    if len(process.stdout) > MAX_OUTPUT_CHARS:
        log_event(
            "ERROR",
            "Research output exceeded maximum allowed size",
        )

        return failure("Research output size limit exceeded")

    # ---------------------------------------------------------
    # 3. JSON PARSING
    # ---------------------------------------------------------

    try:
        payload = json.loads(process.stdout)

    except (TypeError, ValueError) as exc:
        log_event(
            "ERROR",
            f"Invalid JSON output: {type(exc).__name__}",
        )

        return failure("Invalid research agent JSON")

    # ---------------------------------------------------------
    # 4. STRICT PROVENANCE AND SAFETY VALIDATION
    # ---------------------------------------------------------

    if not isinstance(payload, dict):
        return failure("Invalid research payload structure")

    if payload.get("status") != "INTERNAL_RESEARCH_REQUIRES_REVIEW":
        return failure("Invalid research status")

    if payload.get("publication_number") != request.publication_number:
        return failure("Research publication mismatch")

    if payload.get("lot_id") != request.lot_id:
        return failure("Research lot mismatch")

    if payload.get("submission_authorized") is not False:
        return failure("Research submission safety violation")

    tool_trace = payload.get("tool_trace")

    if not isinstance(tool_trace, list):
        return failure("Missing or invalid tool trace")

    if payload.get("tool_calls_count") != len(tool_trace):
        return failure("Inconsistent tool-call count")

    if (
        bool(payload.get("tool_calling_demonstrated"))
        != bool(tool_trace)
    ):
        return failure("Inconsistent tool-calling demonstration")

    # ---------------------------------------------------------
    # 5. RETURN ALLOWED FIELDS ONLY
    # ---------------------------------------------------------

    fields = (
        "status",
        "publication_number",
        "lot_id",
        "answer_fr",
        "tool_calling_demonstrated",
        "tool_calls_count",
        "tool_trace",
        "retrieved_reference_ids",
        "tool_budget_exhausted",
        "semantic_review",
        "human_approval",
        "submission_authorized",
        "model",
        "generated_at_utc",
    )

    result = {
        field: payload.get(field)
        for field in fields
    }

    # Fail closed: never permit submission through research.
    result["submission_authorized"] = False

    log_event(
        "INFO",
        (
            f"Research completed successfully "
            f"publication={request.publication_number} "
            f"lot={request.lot_id} "
            f"tool_calls={len(tool_trace)}"
        ),
    )

    return True, result, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RFP 3.0 Research Worker"
    )

    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one queued research job",
    )

    parser.add_argument(
        "--poll",
        type=float,
        default=2,
        help="Queue polling interval in seconds",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Maximum research subprocess duration",
    )

    args = parser.parse_args()

    if args.poll <= 0 or args.timeout <= 0:
        parser.error("Invalid poll or timeout")

    settings = Settings()
    store = ResearchStore(settings.db_path)

    log_event(
        "INFO",
        (
            "Research worker started "
            f"root={settings.root} "
            f"timeout={args.timeout}s"
        ),
    )

    interrupted = store.fail_interrupted()

    if interrupted:
        log_event(
            "WARNING",
            f"Marked {interrupted} interrupted research jobs FAILED",
        )

    while True:
        job = store.claim()

        if job is None:
            if args.once:
                return 0

            time.sleep(args.poll)
            continue

        run_id, request = job

        log_event(
            "INFO",
            f"Claimed research job run_id={run_id}",
        )

        try:
            success, result, error = run_research(
                settings,
                request,
                timeout=args.timeout,
            )

            store.finish(
                run_id,
                success,
                result,
                error,
            )

            log_event(
                "INFO" if success else "ERROR",
                (
                    f"Research job finished "
                    f"run_id={run_id} "
                    f"status={'SUCCEEDED' if success else 'FAILED'}"
                ),
            )

        except Exception as exc:
            error_type = type(exc).__name__

            log_event(
                "ERROR",
                (
                    f"Unexpected worker exception "
                    f"run_id={run_id} "
                    f"type={error_type}"
                ),
            )

            store.finish(
                run_id,
                False,
                {"submission_authorized": False},
                f"{error_type}: research failed",
            )

        if args.once:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
