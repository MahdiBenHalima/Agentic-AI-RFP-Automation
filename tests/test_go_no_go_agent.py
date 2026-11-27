import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.go_no_go_agent import (
    LotAssessment, Schedule, Evidence, Requirement, Criterion,
    evaluate_checks, decide, utcnow, verify_evidence, BusinessInputs,
)


class GoNoGoDecisionTests(unittest.TestCase):
    def test_missing_inputs_never_go(self):
        checks = evaluate_checks(LotAssessment(lot_id='LOT-0001'), {}, {}, Path('.'), utcnow())
        self.assertEqual(decide(checks)[0], 'REVIEW_REQUIRED')

    def test_expired_verified_deadline_is_no_go(self):
        a = LotAssessment(lot_id='LOT-0001', schedule=Schedule(
            submission_deadline_utc=utcnow() - timedelta(days=1), deadline_verified=True))
        checks = evaluate_checks(a, {}, {}, Path('.'), utcnow())
        self.assertEqual(decide(checks)[0], 'NO_GO')

    def test_unverified_evidence_never_satisfies_mandatory(self):
        a = LotAssessment(lot_id='LOT-0001', requirements=[Requirement(
            id='REQ-1', lot_id='LOT-0001', description='Certification', mandatory=True,
            status='MET', verified=True, evidence=[Evidence(
                source_id='X', source_file='missing.txt', exact_quote='yes', verified=True)])])
        checks = evaluate_checks(a, {}, {}, Path('.'), utcnow())
        self.assertTrue(any('REQ-1' in x for x in checks['unresolved']))

    def test_exact_quote_is_verified_against_real_file(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'proof.txt').write_text('Service de tests d’intrusion web.', encoding='utf-8')
            e = Evidence(source_id='KC-1', source_file='proof.txt', exact_quote='tests d’intrusion web', verified=True)
            self.assertTrue(verify_evidence([e], Path(folder)))

    def test_unknown_soc_not_a_confirmed_inability(self):
        checks = evaluate_checks(LotAssessment(lot_id='LOT-0002'),
                                 {'status': 'NOT_DEMONSTRATED'}, {}, Path('.'), utcnow())
        self.assertEqual(decide(checks)[0], 'REVIEW_REQUIRED')

    def test_duplicate_lots_rejected(self):
        with self.assertRaises(ValueError):
            BusinessInputs(publication_number='123', lots=[LotAssessment(lot_id='A'), LotAssessment(lot_id='A')])


if __name__ == '__main__':
    unittest.main()
