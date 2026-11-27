import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import types

from scripts.proposal_generation_langgraph import (
    evidence_catalog, plan_sections, audit_draft, deterministic_paragraphs,
    create_graph, render_markdown, process, generate_section_llm,
)
from scripts.proposal_generation_agent import build_plan


def fixtures():
    req = {'description_fr': 'Le prestataire doit remettre les livrables de securite documentes.',
           'requirement_type': 'SECURITY', 'evidence_text': 'O adjudicatário deve entregar os relatórios de segurança detalhados.',
           'filename': 'caderno.pdf', 'page_number': 9, 'block_id': 'block9',
           'chunk_id': 'ck9', 'lot_ids': ['LOT-0001'], 'citation_valid': True}
    data = {
      'rfp': {'sha256': 'aaa', 'data': {'requirements': [req], 'rfp_analysis_complete': False,
                                     'document_traversal_complete': False, 'total_chunks': 269, 'processed_chunks': 22}},
      'go_no_go': {'sha256': 'bbb', 'data': {'results': [{'lot_id': 'LOT-0001', 'decision': 'REVIEW_REQUIRED',
                                             'decision_final': False, 'unresolved': ['RFP incomplete']}]}},
      'matching': {'sha256': 'ccc', 'data': {'results': [{'lot_id': 'LOT-0001', 'status': 'PARTIAL_MATCH'}]}},
      'audit': {'sha256': 'ddd', 'data': {'results': [{'lot_id': 'LOT-0001', 'audit_blocked': False}]}},
    }
    return data


class FakeResponse:
    def __init__(self, paragraphs): self.paragraphs = paragraphs


class FakeLLM:
    def __init__(self, payload): self.payload = payload
    def invoke(self, messages):
        from scripts.proposal_generation_langgraph import DraftResponse
        return DraftResponse.model_validate({'paragraphs': self.payload})


class Tests(unittest.TestCase):
    def setUp(self): self.plan = build_plan('123456-2099', 'LOT-0001', fixtures())

    def test_only_explicit_lot_and_lexical_evidence(self):
        catalog = evidence_catalog(self.plan)
        self.assertEqual(len(catalog), 1)
        self.assertEqual(catalog['R0001']['page'], 9)

    def test_missing_lot_is_not_assumed(self):
        self.plan['requirements'][0]['lot_ids'] = []
        self.assertFalse(evidence_catalog(self.plan))

    @unittest.skipUnless(__import__("importlib").util.find_spec("langgraph"), "LangGraph must be installed for integration tests")
    def test_graph_no_llm_fail_closed(self):
        state = create_graph(None).invoke({'plan': self.plan})
        self.assertTrue(state['audit']['mechanical_audit_passed'])
        self.assertFalse(state['audit']['semantic_audit_passed'])
        self.assertEqual(state['audit']['human_approval'], 'PENDING')

    def test_unknown_reference_is_rejected(self):
        sections = [{'key': 'scope', 'paragraphs': [{'text_fr': 'Un texte de longueur suffisante',
                                                     'origin': 'LLM_UNVERIFIED', 'evidence_ids': ['R9999']}]}]
        report = audit_draft(sections, evidence_catalog(self.plan), self.plan['source_sha256'])
        self.assertFalse(report['mechanical_audit_passed'])

    def test_llm_cannot_introduce_unknown_evidence(self):
        cat = evidence_catalog(self.plan)
        section = plan_sections(cat)[0]
        llm = FakeLLM([{'text_fr': 'Le prestataire est certifie selon une norme inconnue.',
                        'evidence_ids': ['R1234']}])
        with self.assertRaises(ValueError): generate_section_llm(section, cat, llm)

    def test_llm_claim_still_requires_review(self):
        cat = evidence_catalog(self.plan)
        section = plan_sections(cat)[0]
        llm = FakeLLM([{'text_fr': 'Le document exige des livrables de securite.',
                        'evidence_ids': ['R0001']}])
        paragraphs = generate_section_llm(section, cat, llm)
        self.assertEqual(paragraphs[0]['semantic_review'], 'PENDING')

    @unittest.skipUnless(__import__("importlib").util.find_spec("langgraph"), "LangGraph must be installed for integration tests")
    def test_missing_requirements_still_creates_safe_draft(self):
        self.plan['requirements'] = []
        state = create_graph(None).invoke({'plan': self.plan})
        report = {'plan': self.plan, 'catalog': state['catalog'], 'sections': state['draft_sections'], 'audit': state['audit']}
        self.assertIn('NE PAS SOUMETTRE', render_markdown(report))
        self.assertIn('Aucune exigence', render_markdown(report))

    def test_fails_closed_for_missing_files(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                process('123456-2099', 'LOT-0001', Path(td), Path(td)/'out', 'json', None)

    @unittest.skipUnless(__import__("importlib").util.find_spec("langgraph"), "LangGraph must be installed for integration tests")
    def test_source_fingerprints_present(self):
        state = create_graph(None).invoke({'plan': self.plan})
        self.assertEqual(state['plan']['source_sha256']['rfp'], 'aaa')


if __name__ == '__main__': unittest.main()
