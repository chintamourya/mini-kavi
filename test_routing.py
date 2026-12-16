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
