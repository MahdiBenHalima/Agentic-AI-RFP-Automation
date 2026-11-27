"""Tests for step 25. Run: python -m unittest discover -s tests -p test_rfp_research_api.py -v"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from scripts.rfp_api import Settings, create_app
from scripts.rfp_research_api import ResearchRequest, ResearchStore
from scripts.rfp_research_worker import run_research

TOKEN = 'test-research-token-012345678901234567'
PUB = '123456-2099'


class ResearchAPITests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.settings = Settings(root=self.root, db_path=self.root / 'data' / 'jobs.db', token=TOKEN)
        self.client = TestClient(create_app(self.settings))
        self.headers = {'Authorization': f'Bearer {TOKEN}'}
        self.req = {'publication_number': PUB, 'lot_id': 'LOT-0001',
                    'question': 'Consulte les exigences et la décision GO/NO-GO'}

    def test_auth_and_health(self):
        self.assertEqual(self.client.post('/research', json=self.req).status_code, 401)
        self.assertEqual(self.client.post('/research', json=self.req, headers={'Authorization':'Bearer bad'}).status_code, 401)
        self.assertEqual(self.client.get('/health').status_code, 200)

    def test_job_queue_and_read(self):
        r = self.client.post('/research', json=self.req, headers=self.headers)
        self.assertEqual(r.status_code, 202, r.text)
        queued = r.json()
        self.assertEqual(queued['status'], 'QUEUED')
        self.assertFalse(queued['submission_authorized'])
        rid = queued['run_id']
        store = ResearchStore(self.settings.db_path)
        claimed = store.claim()
        self.assertEqual(claimed[0], rid)
        store.finish(rid, True, {'status':'INTERNAL_RESEARCH_REQUIRES_REVIEW','submission_authorized':False})
        returned = self.client.get(f'/research/{rid}', headers=self.headers).json()
        self.assertEqual(returned['status'], 'SUCCEEDED')
        self.assertEqual(returned['attempts'], 1)
        self.assertFalse(returned['submission_authorized'])

    def test_invalid_publication_lot_question_model_extra(self):
        bad = ({**self.req, 'publication_number':'../etc'},
               {**self.req, 'lot_id':'LOT-0001/../'},
               {**self.req, 'question':'x'},
               {**self.req, 'model':'unknown'},
               {**self.req, 'max_calls':100},
               {**self.req, 'command':'del *'})
        for item in bad:
            with self.subTest(item=item):
                r = self.client.post('/research', json=item, headers=self.headers)
                self.assertEqual(r.status_code, 422, r.text)

    def test_invalid_and_missing_id(self):
        self.assertEqual(self.client.get('/research/bad', headers=self.headers).status_code, 422)
        self.assertEqual(self.client.get('/research/'+'a'*32, headers=self.headers).status_code, 404)

    def test_queue_limit(self):
        self.settings.max_queued = 1
        self.assertEqual(self.client.post('/research', json=self.req, headers=self.headers).status_code, 202)
        self.assertEqual(self.client.post('/research', json=self.req, headers=self.headers).status_code, 429)

    def test_worker_success_mock(self):
        request = ResearchRequest(**self.req)
        payload = {'status':'INTERNAL_RESEARCH_REQUIRES_REVIEW','publication_number':PUB,
                   'lot_id':'LOT-0001','answer_fr':'Aucune exigence confirmée',
                   'tool_trace':[{'tool':'get_go_no_go_decision','arguments':{},'tool_call_id':'id1'}],
                   'tool_calling_demonstrated':True,'tool_calls_count':1,'submission_authorized':False}
        with patch('scripts.rfp_research_worker.subprocess.run') as runner:
            runner.return_value.returncode = 0
            runner.return_value.stdout = json.dumps(payload)
            ok, result, error = run_research(self.settings, request)
            self.assertTrue(ok, error)
            self.assertFalse(result['submission_authorized'])
            cmd = runner.call_args.args[0]
            self.assertIn('scripts.rfp_tool_calling',cmd)
            self.assertNotIn('submit',cmd)
            self.assertIn('--output',cmd)

    def test_worker_rejects_unsafe_payload(self):
        request = ResearchRequest(**self.req)
        for payload in [
            {'status':'INTERNAL_RESEARCH_REQUIRES_REVIEW','publication_number':PUB,'lot_id':'LOT-0001',
             'tool_trace':[],'tool_calls_count':0,'tool_calling_demonstrated':False,'submission_authorized':True},
            {'status':'INTERNAL_RESEARCH_REQUIRES_REVIEW','publication_number':PUB,'lot_id':'LOT-0003',
             'tool_trace':[],'tool_calls_count':0,'tool_calling_demonstrated':False,'submission_authorized':False},
            {'status':'INTERNAL_RESEARCH_REQUIRES_REVIEW','publication_number':PUB,'lot_id':'LOT-0001',
             'tool_trace':[],'tool_calls_count':2,'tool_calling_demonstrated':True,'submission_authorized':False},
        ]:
            with self.subTest(payload=payload):
                with patch('scripts.rfp_research_worker.subprocess.run') as runner:
                    runner.return_value.returncode = 0
                    runner.return_value.stdout = json.dumps(payload)
                    ok, result, error = run_research(self.settings, request)
                    self.assertFalse(ok)
                    self.assertFalse(result['submission_authorized'])

    def test_interrupted_jobs_fail_closed(self):
        store = ResearchStore(self.settings.db_path)
        job = store.enqueue(ResearchRequest(**self.req), 10)
        store.claim()
        self.assertEqual(store.fail_interrupted(), 1)
        self.assertEqual(store.get(job['run_id'])['status'], 'FAILED')

    def test_no_approval_or_submission_route(self):
        self.assertEqual(self.client.post('/submit', headers=self.headers).status_code, 404)
        self.assertEqual(self.client.post('/research/approve', headers=self.headers).status_code, 405)


if __name__ == '__main__':
    unittest.main()
