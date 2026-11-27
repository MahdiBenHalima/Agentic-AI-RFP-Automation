"""Offline safety tests for orchestration; live LangGraph test requires installed dependency."""
import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

SPEC = importlib.util.spec_from_file_location(
    "rfp_orchestrator",
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "rfp_orchestrator.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'data' / 'agent_outputs' / '123456-2099'
        self.base.mkdir(parents=True)
        self.lot = 'LOT-0001'
        self.args = argparse.Namespace(publication='123456-2099', lots=[self.lot], project_root=self.root,
                                       format='json', inspect_only=False, proposal_llm=False,
                                       model='qwen3:8b', force=False, timeout=10)

    def write(self, relative, obj):
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding='utf-8')
        return path

    def fixture(self):
        self.write('v4/report.json', {'publication_number': '123456-2099', 'processed_chunks': 22,
                                     'total_chunks': 269, 'document_traversal_complete': False,
                                     'rfp_analysis_complete': False, 'requirements': []})
        self.write('matching/lot_scope_diagnostic.json', {'publication_number': '123456-2099',
                                                          'results': [{'lot_id': self.lot, 'status': 'PARTIAL_MATCH'}]})
        self.write('matching/lot_scope_diagnostic_audited.json', {'publication_number': '123456-2099',
                                                                  'results': [{'lot_id': self.lot, 'audit_blocked': False}]})
        self.write('matching/go_no_go_decisions.json', {'publication_number': '123456-2099',
                                                        'results': [{'lot_id': self.lot, 'decision': 'REVIEW_REQUIRED',
                                                                     'decision_final': False}]})

    def test_missing_inputs_fail_closed(self):
        info = mod.check_inputs(self.base, self.args.publication, self.args.lots)
        self.assertEqual(len(info['missing']), 4)
        self.assertFalse(info['lots'][self.lot]['submission_authorized'])

    def test_partial_rfp_retains_gates(self):
        self.fixture()
        lot = mod.check_inputs(self.base, self.args.publication, self.args.lots)['lots'][self.lot]
        self.assertIn('RFP_TRAVERSAL_PARTIAL', lot['blockers'])
        self.assertIn('GO_NO_GO_NOT_FINAL_APPROVED', lot['blockers'])

    def test_publication_mismatch_rejected(self):
        self.fixture()
        self.write('v4/report.json', {'publication_number': 'WRONG'})
        with self.assertRaises(ValueError):
            mod.check_inputs(self.base, self.args.publication, self.args.lots)

    def test_duplicate_lot_rejected(self):
        with self.assertRaises(ValueError):
            mod.distinct_lots([{'lot_id': self.lot}, {'lot_id': self.lot}])

    def test_run_lock_is_exclusive(self):
        lock = self.root / 'lock'
        with mod.RunLock(lock):
            with self.assertRaises(RuntimeError):
                with mod.RunLock(lock):
                    pass
        self.assertFalse(lock.exists())

    def test_proposal_fails_on_unsafe_report(self):
        self.fixture()
        info = mod.check_inputs(self.base, self.args.publication, self.args.lots)
        out = self.base / 'proposals' / self.lot
        out.mkdir(parents=True)
        (out / 'proposal_agent_report.json').write_text(json.dumps({
            'lot_id': self.lot, 'publication_number': self.args.publication,
            'submission_authorized': True, 'status': 'FINAL'}))
        runner = Mock(return_value={'ok': True, 'exit_code': 0})
        result = mod.execute_proposal(self.base, self.base / 'orchestration', self.lot, self.args,
                                      {'inventory': info}, runner=runner)
        self.assertEqual(result['status'], 'FAILED')
        self.assertEqual(result['error'], 'PROPOSAL_UNSAFE_STATE')

    def test_checkpoint_reuse_when_source_unchanged(self):
        self.fixture()
        info = mod.check_inputs(self.base, self.args.publication, self.args.lots)
        out = self.base / 'proposals' / self.lot
        out.mkdir(parents=True)
        path = out / 'proposal_agent_report.json'
        path.write_text(json.dumps({'lot_id': self.lot, 'publication_number': self.args.publication,
                                    'submission_authorized': False, 'status': 'INTERNAL_DRAFT_NOT_FOR_SUBMISSION',
                                    'audit': {'mechanical_audit_passed': True}}))
        runner = Mock(return_value={'ok': True, 'exit_code': 0})
        first = mod.execute_proposal(self.base, self.base / 'orchestration', self.lot, self.args,
                                     {'inventory': info}, runner=runner)
        second = mod.execute_proposal(self.base, self.base / 'orchestration', self.lot, self.args,
                                      {'inventory': info}, runner=runner)
        self.assertEqual(first['status'], 'DONE')
        self.assertEqual(second['status'], 'CACHED')
        self.assertEqual(runner.call_count, 1)

    def test_source_changes_invalidate_checkpoint(self):
        self.fixture()
        info = mod.check_inputs(self.base, self.args.publication, self.args.lots)
        initial = mod.cache_key(info, self.lot, self.args, 'proposal')
        report = json.loads((self.base / 'v4/report.json').read_text())
        report['processed_chunks'] = 23
        self.write('v4/report.json', report)
        changed = mod.cache_key(mod.check_inputs(self.base, self.args.publication, self.args.lots),
                                self.lot, self.args, 'proposal')
        self.assertNotEqual(initial, changed)

    def test_argument_validation(self):
        with self.assertRaises(SystemExit):
            mod.parse_args(['--publication', '123456-2099', '--lots', 'LOT-0001', 'LOT-0001'])


if __name__ == '__main__':
    unittest.main()
