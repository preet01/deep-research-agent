import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

STAGE = Path(__file__).resolve().parent
REPO = STAGE
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(STAGE))
import agents
agents.__path__.insert(0, str(STAGE / 'agents'))
from agents import currency, report_assembly
from consumer import validate_preferences
spec = importlib.util.spec_from_file_location('consumer_server', STAGE / 'ui/server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

class ConsumerTests(unittest.TestCase):
    def test_preferences_validation(self):
        self.assertEqual(validate_preferences({'location':'  Oakland  '}), {'location':'Oakland'})
        for value in ([], {'location':4}, {'secret':'x'}, {'travel':'x'*1501}):
            with self.assertRaises(ValueError): validate_preferences(value)

    def test_currency_without_evidence_is_uncertain(self):
        with patch.object(currency, 'call_gemini_search', return_value=('{"status":"active","generation_status":"current","summary":"Yes"}', [])):
            result=currency.check_candidate(None, {'name':'Example','kind':'product'})
        self.assertEqual(result['status'],'uncertain')
        self.assertEqual(result['generation_status'],'unknown')

    def test_generation_comparison_not_blocked(self):
        self.assertTrue(report_assembly.merged_generation_references('### Sony WH-1000XM5 / XM6'))
        self.assertFalse(report_assembly.merged_generation_references('Compare Sony WH-1000XM5 and XM6 before buying.'))

    def test_new_shortlist_option_is_checked(self):
        from tree import Tree
        drafts=['## My pick\n### Example chair\nUseful.', '## My pick\n### Example chair\nAvailability uncertain.']
        with patch.object(report_assembly,'call_llm',side_effect=drafts), patch.object(report_assembly,'check_candidate',return_value={'name':'Example chair','status':'uncertain','summary':'No sources','sources':[]}) as check:
            body=report_assembly.write_recommendation_shortlist(None,'Chair','Consumer experience: shopping',Tree(),[])
            self.assertIn('uncertain',body)
            self.assertEqual(check.call_count,1)

    def test_unchecked_replacement_is_rejected(self):
        from tree import Tree
        with patch.object(report_assembly,'call_llm',side_effect=['## My pick\n### A','## My pick\n### B']), patch.object(report_assembly,'check_candidate',return_value={'name':'A','status':'uncertain','sources':[]}):
            with self.assertRaises(RuntimeError):
                report_assembly.write_recommendation_shortlist(None,'Chair','',Tree(),[])

    def request(self, path, body):
        handler=object.__new__(server.Handler)
        handler.path=path
        handler._body=lambda:body
        result=[]
        handler._json=lambda code,data:result.append((code,data))
        handler.do_POST()
        return result[0]

    def test_create_carries_context_and_intake_answers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,'RUN_STATE_DIR',Path(tmp)), patch.object(server,'read_preferences',return_value={'location':'Oakland','dining':'vegetarian','shopping':'Android'}), patch.object(server,'load_config',return_value=SimpleNamespace(max_branches=3,max_search_rounds=2)), patch.object(server.spec_agent_a,'draft_research_contract',return_value={'questions':[]}) as draft, patch.object(server,'start_worker'):
            code,data=self.request('/api/runs',{'topic':'Dinner tonight','category':'dining','maxRevisionRounds':1})
            self.assertEqual(code,201)
            self.assertEqual(data['preferences'],{'location':'Oakland','dining':'vegetarian'})
            self.assertIn('vegetarian',draft.call_args.args[1])
            self.assertEqual(data['researchContract']['report_style'],'decision_guide')
            code,result=self.request('/api/runs/'+data['runId']+'/intake',{'answers':[],'autoContinue':True})
            self.assertEqual(code,202)
            self.assertIn('vegetarian',server.read_status(data['runId'])['userGoals'])

    def test_refinement_preserves_parent_and_reuses_tree(self):
        from tree import Tree, Finding
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,'RUN_STATE_DIR',Path(tmp)), patch.object(server,'load_config',return_value=object()), patch.object(server.search,'search_branch',return_value=('',[])), patch.object(server,'node_currency_check',return_value={'currency_report':[]}), patch.object(server,'node_report_assembly',return_value={'final_report_md':'# Updated'}) as assembly, patch.object(server,'node_render'):
            parent='1234567890'; child='abcdef1234'
            directory=Path(tmp)/parent/'rev-1'; directory.mkdir(parents=True)
            (directory/'final_report.html').write_text('original')
            tree=Tree(); tree.add_leaf(['Options'],Finding('Evidence','https://example.com','Example','Evidence',.8,1));tree.save(str(directory/'tree.json'))
            server.write_status(parent,state='complete',revisionDir='rev-1',topic='Dinner',profile='test')
            server.write_status(child,state='running',topic='Dinner',profile='test',userGoals='Quieter',researchContract={})
            server.refine_worker(child,parent,'Quieter')
            self.assertEqual(server.read_status(child)['state'],'complete')
            self.assertEqual((directory/'final_report.html').read_text(),'original')
            self.assertTrue(assembly.call_args.args[0]['tree']['children']['Options']['leaves'])
            self.assertIn('No new sourced findings',assembly.call_args.args[0]['breakdown'])

    def test_details_render_as_markdown(self):
        import markdown
        result=report_assembly.assemble_final('Test',{'a':'## Comparison\n\nEvidence'},'## Limits',{},'## My pick\n\n### Option')
        html=markdown.markdown(result,extensions=['extra'])
        self.assertIn('<h2>Comparison</h2>',html)
        self.assertIn('<details>',html)

if __name__=='__main__': unittest.main()
