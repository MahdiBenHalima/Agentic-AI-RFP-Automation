
import unittest
from scripts.rfp_analysis_v4 import build_chunks, dedupe, norm

class RFPV4Tests(unittest.TestCase):
    def sample(self):
        return [{'document_id':'doc1','filename':'doc.pdf','pages':[
            {'page_number':1,'blocks':[{'block_id':'b1','text':'O adjudicatário deve fornecer suporte técnico durante o contrato.'},
                                        {'block_id':'b2','text':'O adjudicatário deve garantir segurança dos dados.'}]},
            {'page_number':2,'blocks':[]},
            {'page_number':3,'blocks':[{'block_id':'b3','text':'A entidade deve cumprir requisitos de confidencialidade.'}]}]}]

    def test_inventory_all_pages(self):
        chunks, inv = build_chunks(self.sample(), 500)
        self.assertEqual(inv['pages'],3)
        self.assertEqual(inv['nonempty_pages'],2)
        self.assertEqual(len(inv['empty_pages']),1)
        self.assertEqual(inv['blocks'],3)
        self.assertEqual(len(chunks),2)

    def test_stable_hash(self):
        a,_=build_chunks(self.sample(),500)
        b,_=build_chunks(self.sample(),500)
        self.assertEqual([c['chunk_id'] for c in a],[c['chunk_id'] for c in b])

    def test_source_change_invalidates_chunk(self):
        docs=self.sample()
        a,_=build_chunks(docs,500)
        docs[0]['pages'][0]['blocks'][0]['text']+=' Alteração.'
        b,_=build_chunks(docs,500)
        self.assertNotEqual(a[0]['source_hash'],b[0]['source_hash'])

    def test_dedupe_preserves_multiple_citations(self):
        base={'description_fr':'Le titulaire doit assurer la sécurité des données.', 'requirement_type':'SECURITY', 'lot_ids':['LOT-0001'],
              'document_id':'doc1','filename':'doc.pdf','page_number':1,'block_id':'b1','chunk_id':'c1','evidence_text':'citation1'}
        second={**base,'page_number':3,'block_id':'b3','chunk_id':'c2','evidence_text':'citation2'}
        result=dedupe([base,second])
        self.assertEqual(len(result),1)
        self.assertEqual(len(result[0]['citations']),2)

    def test_different_lots_not_deduped(self):
        base={'description_fr':'Le titulaire doit assurer la sécurité des données.', 'requirement_type':'SECURITY', 'lot_ids':['LOT-0001'],
              'document_id':'doc1','filename':'doc.pdf','page_number':1,'block_id':'b1','chunk_id':'c1','evidence_text':'citation1'}
        self.assertEqual(len(dedupe([base,{**base,'lot_ids':['LOT-0002']} ])),2)

    def test_duplicate_page_rejected(self):
        docs=self.sample()
        docs[0]['pages'].append({'page_number':1,'blocks':[]})
        with self.assertRaises(ValueError): build_chunks(docs,500)

if __name__=='__main__': unittest.main()
