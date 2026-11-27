import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'scripts' / 'rfp_tool_calling.py'
SPEC = importlib.util.spec_from_file_location('rfp_tool_calling', SOURCE)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class ToolCallingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pub = '123456-2099'
        self.agent = mod.ReadOnlyRFPTools(self.root, self.pub, 'LOT-0001')
        self.base = self.root / 'data' / 'agent_outputs' / self.pub

    def save(self, filename, obj):
        p = self.base / filename
        mod.atomic_write_json(p, obj)
        return p

    def test_reject_publication_path_traversal(self):
        with self.assertRaises(ValueError):
            mod.ReadOnlyRFPTools(self.root, '../secrets', 'LOT-0001')

    def test_reject_lot_path_traversal(self):
        with self.assertRaises(ValueError):
            mod.ReadOnlyRFPTools(self.root, self.pub, '../../LOT-0001')

    def test_missing_rfp_returns_explicit_error(self):
        self.assertEqual(self.agent.overview()['error'], 'SOURCE_MISSING')
        self.assertFalse(self.agent.overview()['submission_authorized'])

    def test_mismatched_publication_rejected(self):
        self.save('v4/report.json', {'publication_number': '999999-2026'})
        self.assertEqual(self.agent.overview()['error'], 'PUBLICATION_MISMATCH')

    def test_requirements_filter_lot_and_citation(self):
        self.save('v4/report.json', {'publication_number': self.pub, 'rfp_analysis_complete': False,
            'requirements': [
                {'description_fr': 'One', 'lot_ids': ['LOT-0001'], 'evidence_text': 'Exact quote',
                 'block_id': 'b1', 'document_id': 'd1', 'citation_valid': True},
                {'description_fr': 'Two', 'lot_ids': ['LOT-0002'], 'evidence_text': 'Wrong lot', 'citation_valid': True},
                {'description_fr': 'Three', 'lot_ids': [], 'evidence_text': 'No assigned lot', 'citation_valid': True},
                {'description_fr': 'Four', 'lot_ids': ['LOT-0001'], 'evidence_text': 'Bad quote', 'citation_valid': False}]})
        result = self.agent.requirements()
        self.assertEqual(result['count'], 1)
        self.assertEqual(result['items'][0]['citations'][0]['reference'], 'RFP:d1:b1')
        self.assertFalse(result['rfp_complete'])
        self.assertEqual(result['items'][0]['semantic_legal_validation'], 'PENDING')

    def test_deduplicated_v4_citations_preserved(self):
        self.save('v4/report.json', {'requirements': [{
            'lot_ids': ['LOT-0001'], 'description_fr': 'Obligation',
            'citations': [
                {'document_id': 'doc', 'block_id': 'b1', 'evidence_text': 'citation A'},
                {'document_id': 'doc', 'block_id': 'b2', 'evidence_text': 'citation B'}]
        }]})
        rows = self.agent.requirements()['items']
        self.assertEqual(len(rows[0]['citations']), 2)

    def test_requirement_list_bound(self):
        self.save('v4/report.json', {'requirements': [
            {'description_fr': str(i), 'lot_ids': ['LOT-0001'], 'evidence_text': 'obligation',
             'document_id': 'd', 'block_id': str(i)} for i in range(20)]})
        result = self.agent.requirements(limit=999)
        self.assertEqual(len(result['items']), 12)
        self.assertTrue(result['truncated'])

    def test_decision_never_authorizes_submission(self):
        self.save('matching/go_no_go_decisions.json', {'results': [{
            'lot_id': 'LOT-0001', 'decision': 'GO', 'decision_final': True,
            'unresolved': [], 'hard_stops': []}]})
        result = self.agent.decision()
        self.assertEqual(result['decision'], 'GO')
        self.assertFalse(result['submission_authorized'])

    def test_duplicate_lot_decision_fail_closed(self):
        self.save('matching/go_no_go_decisions.json', {'results': [
            {'lot_id': 'LOT-0001'}, {'lot_id': 'LOT-0001'}]})
        self.assertEqual(self.agent.decision()['error'], 'LOT_DECISION_MISSING_OR_DUPLICATED')

    def test_matching_audit_is_not_commercial_verification(self):
        self.save('matching/lot_scope_diagnostic.json', {'results': [{'lot_id': 'LOT-0001', 'status': 'PARTIAL_MATCH'}]})
        self.save('matching/lot_scope_diagnostic_audited.json', {'results': [{'lot_id': 'LOT-0001', 'audit_blocked': False}]})
        result = self.agent.matching_audit()
        self.assertFalse(result['company_evidence_commercially_verified'])
        self.assertFalse(result['audit']['audit_blocked'])

    def test_invalid_search_mode_or_query_does_not_query_db(self):
        self.assertEqual(self.agent.search_company('x')['error'], 'INVALID_QUERY_LENGTH')
        self.assertEqual(self.agent.search_company('cybersecurite', mode='invalid')['error'], 'INVALID_SEARCH_MODE')

    def test_format_hits_ref_and_unverified_label(self):
        hits = [{'id': 376, 'document_type': 'company_knowledge', 'title': 'Audit',
                 'content': 'Representative source', 'metadata': {'source_kind': 'representative_internal'}}]
        found = mod.ReadOnlyRFPTools._format_hits(hits, 4)
        self.assertEqual(found[0]['reference'], 'KC-376')
        self.assertEqual(found[0]['commercial_verification'], 'NOT_VERIFIED')
        self.assertEqual(found[0]['content_sha256'], mod.sha('Representative source'))

    def test_atomic_json(self):
        p = self.save('tool_calling/x.json', {'submission_authorized': False})
        self.assertFalse(json.loads(p.read_text(encoding='utf-8'))['submission_authorized'])

    def test_no_mutation_or_submission_tools_declared(self):
        import ast
        tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
        functions = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        for fn in ['approve_offer', 'submit_tender', 'delete_tender', 'write_requirement']:
            self.assertNotIn(fn, functions)


if __name__ == '__main__':
    unittest.main()
