import json
import tempfile
import unittest
from pathlib import Path
from scripts.proposal_generation_agent import build_plan, render_markdown, select_requirements, main


def inputs():
    r = {'rfp_analysis_complete':False,'document_traversal_complete':False,'total_chunks':269,'processed_chunks':22,'requirements':[{'description_fr':'Exigence de sécurité explicitement décrite dans le cahier des charges','requirement_type':'SECURITY','evidence_text':'O adjudicatário deve garantir a segurança dos serviços.','filename':'tender.pdf','page_number':7,'block_id':'B7','chunk_id':'C7','citation_valid':True,'lot_ids':['LOT-0001']},{'description_fr':'Exigence sans attribution de lot','lot_ids':[]}]}
    return {'rfp':{'data':r,'sha256':'a'},'go_no_go':{'data':{'results':[{'lot_id':'LOT-0001','decision':'REVIEW_REQUIRED','decision_final':False,'unresolved':['budget missing']}]},'sha256':'b'},'matching':{'data':{'results':[{'lot_id':'LOT-0001','status':'PARTIAL_MATCH'}]},'sha256':'c'},'audit':{'data':{'results':[{'lot_id':'LOT-0001','audit_blocked':False}]},'sha256':'d'}}

class ProposalTests(unittest.TestCase):
    def test_partial_never_authorized(self):
        p=build_plan('123456-2099','LOT-0001',inputs())
        self.assertFalse(p['submission_authorized'])
        self.assertIn('RFP_TRAVERSAL_PARTIAL',p['blockers'])
    def test_quote_is_preserved(self):
        p=build_plan('123456-2099','LOT-0001',inputs())
        self.assertIn('O adjudicatário deve garantir',render_markdown(p))
    def test_unassigned_not_silently_applied(self):
        selected,unknown=select_requirements(inputs()['rfp']['data'],'LOT-0001')
        self.assertEqual((len(selected),unknown),(1,1))
    def test_missing_decision_rejected(self):
        i=inputs();i['go_no_go']['data']['results']=[]
        with self.assertRaises(ValueError):build_plan('123456-2099','LOT-0001',i)
    def test_unverified_citation_excluded(self):
        i=inputs();i['rfp']['data']['requirements'][0]['citation_valid']=False
        self.assertEqual(len(build_plan('123456-2099','LOT-0001',i)['requirements']),0)
    def test_missing_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):main(['--publication','123456-2099','--lot','LOT-0001','--base',d])

if __name__=='__main__':unittest.main()
