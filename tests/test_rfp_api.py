"""API contract/security + durable job tests, no Ollama required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from scripts.rfp_api import JobStore, Settings, WorkflowCreate, create_app, safe_read
from scripts.rfp_worker import run_job

PUB = '123456-2099'
TOKEN = 'local-development-test-token-012345678901'

class APITests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = Settings(root=self.root, db_path=self.root / 'jobs.db', token=TOKEN)
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.auth = {'Authorization': f'Bearer {TOKEN}'}
        self.base = self.root / 'data' / 'agent_outputs' / PUB
        self.base.mkdir(parents=True)

    def save(self, rel, obj):
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding='utf-8')
        return path

    def fixture(self):
        self.save('v4/report.json', {'publication_number': PUB, 'total_chunks': 269,
                  'processed_chunks': 22, 'rfp_analysis_complete': False,
                  'document_traversal_complete': False,
                  'requirements': [{'lot_ids':['LOT-0001'], 'description_fr':'Example'}]})
        self.save('matching/go_no_go_decisions.json', {'publication_number': PUB, 'results': [
            {'lot_id':'LOT-0001', 'decision':'REVIEW_REQUIRED', 'decision_final':False}]})

    def test_health_public_no_sensitive_data(self):
        r = self.client.get('/health')
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()['submission_authorized'])

    def test_data_requires_token(self):
        self.fixture()
        self.assertEqual(self.client.get(f'/tenders/{PUB}/summary').status_code, 401)
        self.assertEqual(self.client.get(f'/tenders/{PUB}/summary', headers={'Authorization':'Bearer wrong'}).status_code, 401)

    def test_partial_summary_not_complete(self):
        self.fixture()
        r = self.client.get(f'/tenders/{PUB}/summary', headers=self.auth)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['processed_chunks'], 22)
        self.assertFalse(r.json()['rfp_analysis_complete'])

    def test_requirements_lot_filter(self):
        self.fixture()
        r = self.client.get(f'/tenders/{PUB}/requirements?lot=LOT-0003', headers=self.auth)
        self.assertEqual(r.json()['total'], 0)
        self.assertEqual(self.client.get(f'/tenders/{PUB}/requirements?lot=bad', headers=self.auth).status_code, 422)

    def test_paths_rejected_and_missing_report(self):
        self.assertEqual(self.client.get('/tenders/invalid/summary', headers=self.auth).status_code, 422)
        self.assertEqual(self.client.get(f'/tenders/{PUB}/reports/rfp', headers=self.auth).status_code, 404)
        self.assertEqual(self.client.get(f'/tenders/{PUB}/reports/invalid', headers=self.auth).status_code, 422)

    def test_mismatch_fail_closed(self):
        self.save('v4/report.json', {'publication_number':'wrong'})
        self.assertEqual(self.client.get(f'/tenders/{PUB}/summary', headers=self.auth).status_code, 409)

    def test_enqueue_and_persistence(self):
        payload = {'publication_number': PUB, 'lots':['LOT-0001'], 'inspect_only':True}
        r = self.client.post('/workflows', headers=self.auth, json=payload)
        self.assertEqual(r.status_code, 202, r.text)
        item = r.json()
        self.assertEqual(item['status'], 'QUEUED')
        self.assertFalse(item['submission_authorized'])
        db2 = JobStore(self.settings.db_path)
        self.assertEqual(db2.get(item['run_id'])['status'], 'QUEUED')
        self.assertEqual(self.client.get(f"/workflows/{item['run_id']}", headers=self.auth).status_code, 200)
        claimed = db2.claim()
        self.assertEqual(claimed[0], item['run_id'])
        self.assertEqual(db2.get(item['run_id'])['status'], 'RUNNING')
        db2.finish(item['run_id'], True, {'status':'INSPECTED_ONLY','submission_authorized':False})
        self.assertEqual(db2.get(item['run_id'])['status'], 'SUCCEEDED')

    def test_reject_unsafe_inputs(self):
        samples = [
            {'publication_number':'../bad','lots':['LOT-0001']},
            {'publication_number':PUB,'lots':['LOT-0001','LOT-0001']},
            {'publication_number':PUB,'lots':['LOT-0001;rm']},
            {'publication_number':PUB,'lots':['LOT-0001'],'model':'evil'},
            {'publication_number':PUB,'lots':['LOT-0001'],'arbitrary_command':'shell'},
        ]
        for payload in samples:
            with self.subTest(payload=payload):
                r = self.client.post('/workflows', headers=self.auth, json=payload)
                self.assertEqual(r.status_code, 422, r.text)

    def test_queue_full(self):
        self.settings.max_queued = 1
        payload = {'publication_number':PUB,'lots':['LOT-0001']}
        self.assertEqual(self.client.post('/workflows', headers=self.auth, json=payload).status_code, 202)
        self.assertEqual(self.client.post('/workflows', headers=self.auth, json=payload).status_code, 429)

    def test_no_submission_route(self):
        self.assertEqual(self.client.post('/submit', headers=self.auth).status_code, 404)

    def test_worker_command_allowlisted(self):
        request = WorkflowCreate(publication_number=PUB, lots=['LOT-0001'], inspect_only=True)
        with patch('scripts.rfp_worker.subprocess.run') as runner:
            runner.return_value.returncode = 1
            runner.return_value.stdout = ''
            runner.return_value.stderr = ''
            success, data, error = run_job(self.settings, request)
            self.assertFalse(success)
            cmd = runner.call_args.args[0]
            self.assertIn('scripts.rfp_orchestrator', cmd)
            self.assertIn('--inspect-only', cmd)
            self.assertNotIn('--proposal-llm', cmd)
            self.assertFalse(data['submission_authorized'])

if __name__ == '__main__':
    unittest.main()
