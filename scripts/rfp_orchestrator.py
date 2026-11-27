
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_INPUTS = {
    'rfp': 'v4/report.json',
    'matching': 'matching/lot_scope_diagnostic.json',
    'audit': 'matching/lot_scope_diagnostic_audited.json',
    'go_no_go': 'matching/go_no_go_decisions.json',
}
SAFE_LOT = re.compile(r'^LOT-[A-Za-z0-9_-]{1,32}$')
SAFE_PUBLICATION = re.compile(r'^[0-9]{4,12}-[0-9]{4}$')


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False, suffix='.tmp') as out:
        tmp = Path(out.name)
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def load_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Expected object in {path}')
    return data


def distinct_lots(rows: Any) -> dict[str, dict]:
    if not isinstance(rows, list):
        return {}
    output: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('lot_id'), str):
            continue
        lot = row['lot_id']
        if lot in output:
            raise ValueError(f'Duplicate lot {lot}')
        output[lot] = row
    return output


def check_inputs(base: Path, publication: str, lots: list[str]) -> dict:
    files: dict[str, dict] = {}
    missing: list[str] = []
    for key, relative in REQUIRED_INPUTS.items():
        path = base / relative
        if not path.is_file():
            missing.append(key)
            continue
        data = load_object(path)
        declared = data.get('publication_number')
        if declared is not None and declared != publication:
            raise ValueError(f'Publication mismatch in {key}: {declared}')
        files[key] = {'path': str(path), 'sha256': file_hash(path), 'data': data}
    risks = []
    if missing:
        risks.append('MISSING_INPUTS:' + ','.join(missing))
    rfp = files.get('rfp', {}).get('data', {})
    if rfp.get('document_traversal_complete') is not True:
        risks.append('RFP_TRAVERSAL_PARTIAL')
    if rfp.get('rfp_analysis_complete') is not True:
        risks.append('RFP_NOT_VALIDATED')
    go = distinct_lots(files.get('go_no_go', {}).get('data', {}).get('results'))
    matching = distinct_lots(files.get('matching', {}).get('data', {}).get('results'))
    audit = distinct_lots(files.get('audit', {}).get('data', {}).get('results'))
    summary = {}
    for lot in lots:
        blockers = list(risks)
        if lot not in matching:
            blockers.append('MATCHING_MISSING')
        if lot not in audit:
            blockers.append('AUDIT_MISSING')
        if audit.get(lot, {}).get('audit_blocked') is not False:
            blockers.append('AUDIT_NOT_CLEARED')
        decision = go.get(lot, {})
        if decision.get('decision') != 'GO' or decision.get('decision_final') is not True:
            blockers.append('GO_NO_GO_NOT_FINAL_APPROVED')
        summary[lot] = {'decision': decision.get('decision', 'UNKNOWN'),
                        'matching_status': matching.get(lot, {}).get('status', 'UNKNOWN'),
                        'audit_blocked': audit.get(lot, {}).get('audit_blocked'),
                        'blockers': list(dict.fromkeys(blockers)),
                        'submission_authorized': False}
    return {'inputs': {k: {'path': v['path'], 'sha256': v['sha256']} for k,v in files.items()},
            'missing': missing, 'rfp_processed_chunks': rfp.get('processed_chunks'),
            'rfp_total_chunks': rfp.get('total_chunks'),
            'rfp_complete': rfp.get('rfp_analysis_complete') is True,
            'lots': summary}


def run_command(command: list[str], project_root: Path, timeout: int) -> dict:
    started = time.monotonic()
    try:
        cp = subprocess.run(command, cwd=project_root, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=timeout, check=False)
        return {'ok': cp.returncode == 0, 'exit_code': cp.returncode,
                'stdout_tail': cp.stdout[-3000:], 'stderr_tail': cp.stderr[-3000:],
                'duration_seconds': round(time.monotonic()-started, 3)}
    except subprocess.TimeoutExpired as e:
        return {'ok': False, 'exit_code': None, 'error': 'TIMEOUT',
                'duration_seconds': round(time.monotonic()-started, 3)}
    except OSError as e:
        return {'ok': False, 'exit_code': None, 'error': f'{type(e).__name__}: {e}'}


def stage_checkpoint_path(outdir: Path, stage: str, lot: str | None = None) -> Path:
    return outdir / 'checkpoints' / (f'{stage}_{lot}.json' if lot else f'{stage}.json')


def cache_key(inputs: dict, lot: str, args: argparse.Namespace, stage: str) -> str:
    payload = {'source_sha256': inputs['inputs'], 'lot': lot, 'stage': stage,
               'no_llm': not args.proposal_llm, 'format': args.format,
               'model': args.model, 'engine_version': 1}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def execute_proposal(base: Path, outdir: Path, lot: str, args: argparse.Namespace,
                     state: dict, runner=run_command) -> dict:
    checkpoint = stage_checkpoint_path(outdir, 'proposal', lot)
    key = cache_key(state['inventory'], lot, args, 'proposal')
    output = base / 'proposals' / lot
    report_path = output / 'proposal_agent_report.json'
    if checkpoint.exists() and report_path.is_file() and not args.force:
        old = load_object(checkpoint)
        if old.get('cache_key') == key and old.get('status') == 'DONE' and old.get('report_sha256') == file_hash(report_path):
            cached_report = load_object(report_path)
            if (cached_report.get('submission_authorized') is False
                    and cached_report.get('status') == 'INTERNAL_DRAFT_NOT_FOR_SUBMISSION'
                    and cached_report.get('publication_number') == args.publication
                    and cached_report.get('lot_id') == lot):
                return {'status': 'CACHED', 'report': str(report_path), 'submission_authorized': False}
    command = [sys.executable, '-m', 'scripts.proposal_generation_langgraph',
               '--publication', args.publication, '--lot', lot, '--format', args.format,
               '--base', str(base), '--output', str(output)]
    if not args.proposal_llm:
        command += ['--no-llm']
    else:
        command += ['--model', args.model]
    result = runner(command, args.project_root, args.timeout)
    if not result['ok']:
        return {'status': 'FAILED', 'execution': result, 'submission_authorized': False}
    if not report_path.is_file():
        return {'status': 'FAILED', 'error': 'PROPOSAL_REPORT_MISSING', 'execution': result,
                'submission_authorized': False}
    report = load_object(report_path)
    if report.get('publication_number') != args.publication or report.get('lot_id') != lot:
        return {'status': 'FAILED', 'error': 'PROPOSAL_REPORT_IDENTITY_MISMATCH',
                'submission_authorized': False}
    if report.get('submission_authorized') is not False or report.get('status') != 'INTERNAL_DRAFT_NOT_FOR_SUBMISSION':
        return {'status': 'FAILED', 'error': 'PROPOSAL_UNSAFE_STATE', 'submission_authorized': False}
    checkpoint_record = {'status': 'DONE', 'cache_key': key, 'report': str(report_path),
                         'report_sha256': file_hash(report_path), 'recorded_at_utc': utcnow()}
    atomic_json(checkpoint, checkpoint_record)
    return {'status': 'DONE', 'report': str(report_path), 'execution': result,
            'mechanical_audit_passed': report.get('audit', {}).get('mechanical_audit_passed'),
            'submission_authorized': False}


class WorkflowState(TypedDict, total=False):
    go_refresh: dict
    inventory: dict
    stage_results: dict
    workflow_status: str


def build_graph(base: Path, outdir: Path, args: argparse.Namespace, runner=run_command):
    try:
        from langgraph.graph import StateGraph, START, END
    except ImportError as exc:
        raise RuntimeError('langgraph required: pip install langgraph') from exc

    def refresh_go_node(state: WorkflowState) -> dict:
        if not args.refresh_go:
            return {'go_refresh': {'status': 'REUSED_EXISTING_REPORT'}}
        matching_dir = base / 'matching'
        needed = [matching_dir / name for name in ('go_no_go_business_inputs.json',
                   'lot_scope_diagnostic.json', 'lot_scope_diagnostic_audited.json')]
        if not all(p.is_file() for p in needed):
            return {'go_refresh': {'status': 'FAILED_MISSING_BUSINESS_INPUTS'}}
        command = [sys.executable, '-m', 'scripts.go_no_go_agent',
                   '--publication', args.publication, '--no-llm']
        execution = runner(command, args.project_root, args.timeout)
        return {'go_refresh': {'status': 'DONE' if execution['ok'] else 'FAILED',
                               'execution': execution}}

    def inventory_node(state: WorkflowState) -> dict:
        return {'inventory': check_inputs(base, args.publication, args.lots)}

    def proposal_node(state: WorkflowState) -> dict:
        result = {}
        for lot in args.lots:
            if state['go_refresh']['status'].startswith('FAILED'):
                result[lot] = {'status': 'BLOCKED_GO_REFRESH_FAILED', 'submission_authorized': False}
            elif state['inventory']['missing']:
                result[lot] = {'status': 'BLOCKED_MISSING_INPUTS', 'submission_authorized': False}
            elif args.inspect_only:
                result[lot] = {'status': 'NOT_EXECUTED_INSPECTION', 'submission_authorized': False}
            else:
                result[lot] = execute_proposal(base, outdir, lot, args, state, runner=runner)
        return {'stage_results': result}

    def finalize_node(state: WorkflowState) -> dict:
        # Source mutation during the run invalidates any draft; do not silently bless stale inputs.
        current = check_inputs(base, args.publication, args.lots)
        if current['inputs'] != state['inventory']['inputs']:
            return {'workflow_status': 'BLOCKED_STALE_INPUTS'}
        statuses = {r['status'] for r in state['stage_results'].values()}
        if any(s in {'FAILED', 'BLOCKED_MISSING_INPUTS', 'BLOCKED_GO_REFRESH_FAILED'} for s in statuses):
            status = 'BLOCKED'
        elif args.inspect_only:
            status = 'INSPECTED_ONLY'
        else:
            status = 'INTERNAL_DRAFTS_READY_FOR_REVIEW'
        return {'workflow_status': status}

    graph = StateGraph(WorkflowState)
    graph.add_node('refresh_go', refresh_go_node)
    graph.add_node('inventory', inventory_node)
    graph.add_node('proposal', proposal_node)
    graph.add_node('finalize', finalize_node)
    graph.add_edge(START, 'refresh_go')
    graph.add_edge('refresh_go', 'inventory')
    graph.add_edge('inventory', 'proposal')
    graph.add_edge('proposal', 'finalize')
    graph.add_edge('finalize', END)
    return graph.compile()


class RunLock:
    def __init__(self, path: Path):
        self.path = path
        self.fd = None
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise RuntimeError(f'Another run may be active. Check lock manually: {self.path}') from exc
        os.write(self.fd, f'pid={os.getpid()} started={utcnow()}\n'.encode())
        return self
    def __exit__(self, *_):
        if self.fd is not None:
            os.close(self.fd)
            self.path.unlink(missing_ok=True)


def orchestrate(args: argparse.Namespace, runner=run_command) -> dict:
    base = args.project_root / 'data' / 'agent_outputs' / args.publication
    outdir = base / 'orchestration'
    outdir.mkdir(parents=True, exist_ok=True)
    with RunLock(outdir / '.orchestrator.lock'):
        started = utcnow()
        graph = build_graph(base, outdir, args, runner=runner)
        try:
            state = graph.invoke({})
            result = {'schema_version': '1.0', 'run_id': uuid.uuid4().hex,
                      'publication_number': args.publication,
                      'started_at_utc': started, 'finished_at_utc': utcnow(),
                      'status': state['workflow_status'], 'inventory': state['inventory'],
                      'stages': {'go_refresh': state['go_refresh'], 'proposal': state['stage_results']},
                      'submission_authorized': False,
                      'notes': ['Snapshot-based orchestration; upstream collectors and RFP processing are not re-run.',
                                'All proposals remain internal drafts; semantic and legal review pending.']}
        except Exception as exc:
            result = {'schema_version': '1.0', 'run_id': uuid.uuid4().hex,
                      'publication_number': args.publication, 'started_at_utc': started,
                      'finished_at_utc': utcnow(), 'status': 'FAILED',
                      'error': f'{type(exc).__name__}: {str(exc)[:700]}',
                      'submission_authorized': False}
        atomic_json(outdir / 'latest_run.json', result)
        history_path = outdir / f"run_{result['run_id']}.json"
        atomic_json(history_path, result)
        return result


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='RFP multi-agent orchestration (internal drafts only)')
    p.add_argument('--publication', required=True)
    p.add_argument('--lots', nargs='+', required=True)
    p.add_argument('--project-root', type=Path, default=ROOT)
    p.add_argument('--format', choices=['json', 'md', 'docx', 'pdf', 'all'], default='all')
    p.add_argument('--inspect-only', action='store_true', help='Read and verify upstream outputs; no proposal generation')
    p.add_argument('--proposal-llm', action='store_true', help='Opt in to Ollama for proposal drafting')
    p.add_argument('--refresh-go', action='store_true', help='Recompute GO/NO-GO deterministically before proposals')
    p.add_argument('--model', default=os.getenv('OLLAMA_MODEL', 'qwen3:8b'))
    p.add_argument('--force', action='store_true', help='Ignore valid proposal stage checkpoint')
    p.add_argument('--timeout', type=int, default=900)
    args = p.parse_args(argv)
    if not SAFE_PUBLICATION.fullmatch(args.publication):
        p.error('Invalid publication number')
    if len(set(args.lots)) != len(args.lots) or any(not SAFE_LOT.fullmatch(x) for x in args.lots):
        p.error('Invalid or duplicated lots')
    if args.timeout < 1:
        p.error('timeout must be positive')
    args.project_root = args.project_root.resolve()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    result = orchestrate(args)
    print(json.dumps({'status': result['status'], 'publication_number': args.publication,
                      'lots': args.lots, 'submission_authorized': False,
                      'report': str(args.project_root / 'data' / 'agent_outputs' /
                                    args.publication / 'orchestration' / 'latest_run.json')},
                     ensure_ascii=False, indent=2))
    return 0 if result['status'] in {'INSPECTED_ONLY', 'INTERNAL_DRAFTS_READY_FOR_REVIEW'} else 1


if __name__ == '__main__':
    raise SystemExit(main())
