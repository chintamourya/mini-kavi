import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cloud
import kavi


class SemanticRoutingTests(unittest.TestCase):
    def test_router_validates_decision_and_uses_conversation(self):
        create=Mock(return_value=SimpleNamespace(status='completed',output_text='{"action":"retrieve","reply":"","query":"anger at work"}'))
        fake=SimpleNamespace(responses=SimpleNamespace(create=create))
        history=[{'role':'user','content':'I am angry at a colleague.'}]
        with patch('cloud.client',return_value=fake):
            result=cloud.route_question('What about that at work?',history)
        self.assertEqual(result['query'],'anger at work')
        import json
        self.assertEqual(json.loads(create.call_args.kwargs['input'])['conversation'],history)
        self.assertEqual(json.loads(create.call_args.kwargs['input'])['_required_output_format'],'json')

    def test_router_rejects_malformed_and_mixed_decisions(self):
        for output in ('null','{}','not-json','{"action":"reply","reply":"","query":""}',
                       '{"action":"retrieve","reply":"An ungrounded answer","query":"anger"}'):
            with self.subTest(output=output):
                fake=SimpleNamespace(responses=SimpleNamespace(create=Mock(return_value=SimpleNamespace(status='completed',output_text=output))))
                with patch('cloud.client',return_value=fake), self.assertRaises(cloud.GenerationResponseError):
                    cloud.route_question('A message')

    def test_semantic_reply_clarification_and_decline_never_retrieve(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)), patch('kavi.graph_build',return_value=kavi.nx.DiGraph()):
            engine=kavi.Kavi([kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','A passage')],'azure',prepare_cloud=False)
            engine.retrieve=Mock(side_effect=AssertionError('must not retrieve'))
            for action,reply in (('reply','Hello, what would you like to explore?'),('clarify','What has been on your mind?'),('decline','')):
                with self.subTest(action=action), patch('cloud.route_question',return_value={'action':action,'reply':reply,'query':''}), patch('cloud.generate',side_effect=AssertionError('must not generate')):
                    result=engine.ask('Just checking whether someone is here',semantic_route=True)
                    self.assertEqual(result['citations'],[])
                    self.assertEqual(result['abstained'],action=='decline')
                    if reply:
                        self.assertEqual(result['answer'],reply)
            engine.retrieve.assert_not_called()

    def test_semantic_followup_uses_resolved_query_and_keeps_grounding_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)), patch('kavi.graph_build',return_value=kavi.nx.DiGraph()):
            passage=kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','A passage')
            engine=kavi.Kavi([passage],'azure',prepare_cloud=False)
            engine._remember_turn('session','I keep getting angry at work.','Earlier answer.')
            engine.retrieve=Mock(return_value=[passage])
            route={'action':'retrieve','reply':'','query':'philosophical perspective on anger at work'}
            with patch('cloud.route_question',return_value=route) as router, patch('cloud.generate',return_value={'status':'abstain','claims':[]}) as generate:
                result=engine.ask('Could you explain that differently?',conversation_id='session',semantic_route=True)
            self.assertTrue(result['abstained'])
            self.assertEqual(engine.retrieve.call_args.args[0],route['query'])
            self.assertIn('angry at work',router.call_args.args[1][0]['content'])
            self.assertEqual(generate.call_args.args[1]['question'],'Could you explain that differently?')

class EmotionalSupportFlowTests(unittest.TestCase):
    def _engine(self):
        import test_kavi
        fixtures=test_kavi.Tests()
        passages,source,target=fixtures._retrieval_fixture()
        engine=kavi.Kavi(passages,'tfidf')
        engine.retrieve=Mock(return_value=[source,target])
        return engine,fixtures._valid_answer_payload(source,target)

    def test_reported_conversation_preserves_concern_for_followup(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)):
            engine,draft=self._engine()
            routes=[
                {'action':'reply','reply':'I am here to listen.','query':''},
                {'action':'reply','reply':'What would you like to explore?','query':''},
                {'action':'retrieve','reply':'','query':'philosophical perspective on feeling low and anxious'},
                {'action':'retrieve','reply':'','query':'philosophical reflection on feeling low and anxious'},
            ]
            with patch('cloud.route_question',side_effect=routes), patch('cloud.generate',return_value=draft) as generation, patch('cloud.verify_claims',return_value=[{'index':i,'supported':True,'rationale':'Supported by the quotation.'} for i in range(2)]):
                for question in ('hello kavi','how u doing','good as well',"i'm feeling low and anxious these days",'help me come out of this'):
                    result=engine.ask(question,semantic_route=True,conversation_id='reported-flow')
                    self.assertFalse(result['abstained'])
                self.assertEqual(len(result['citations']),2)
                payload=generation.call_args.args[1]
                self.assertIn('anxious',payload['resolved_question'])
                self.assertTrue(any('feeling low' in turn['content'] for turn in payload['conversation']))

    def test_repair_receives_rejected_draft_and_specific_verifier_feedback(self):
        import copy
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)):
            engine,draft=self._engine();payloads=[]
            def generate(prompt,payload,**kwargs):
                payloads.append(copy.deepcopy(payload));return draft
            checks=[{'index':0,'supported':False,'rationale':'Do not promise a change in the user emotional state.'},{'index':1,'supported':True,'rationale':'Direct source description.'}]
            route={'action':'retrieve','reply':'','query':'a philosophical reflection on worry'}
            with patch('cloud.route_question',return_value=route),patch('cloud.generate',side_effect=generate),patch('cloud.verify_claims',side_effect=[checks,[{**check,'supported':True} for check in checks]]):
                result=engine.ask('A philosophical perspective on worry?',semantic_route=True)
            self.assertFalse(result['abstained'])
            self.assertEqual(payloads[1]['previous_draft'],draft)
            self.assertIn('emotional state',payloads[1]['validation_feedback'][0]['reason'])

    def test_exhausted_validation_is_a_generation_error_not_corpus_abstention(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)):
            engine,draft=self._engine()
            route={'action':'retrieve','reply':'','query':'a philosophical reflection on worry'}
            checks=[{'index':i,'supported':False,'rationale':'Unsupported claim.'} for i in range(2)]
            with patch('cloud.route_question',return_value=route),patch('cloud.generate',return_value=draft),patch('cloud.verify_claims',return_value=checks):
                with self.assertRaisesRegex(cloud.GenerationResponseError,'could not be verified'):
                    engine.ask('A philosophical perspective on worry?',semantic_route=True,conversation_id='failed-draft')
            history=engine._conversation_history('failed-draft')
            self.assertEqual(history[0]['content'],'A philosophical perspective on worry?')
            self.assertEqual(history[1]['content'],'No verified answer was delivered to this message.')
