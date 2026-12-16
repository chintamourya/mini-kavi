"""Streaming transport, provisional text, and cloud-free fast-path regressions."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app
import cloud
import kavi


async def _collect(response):
    return [frame async for frame in response.body_iterator]


class StreamingTests(unittest.TestCase):
    def test_partial_json_draft_handles_escapes_and_incomplete_unicode(self):
        self.assertEqual(cloud._draft_text('{"text":"Look at your mi'), 'Look at your mi')
        self.assertEqual(cloud._draft_text('{"text":"Say \\"hello\\""}'), 'Say "hello"')
        self.assertEqual(cloud._draft_text('{"text":"Mind \\u20'), 'Mind ')
        self.assertEqual(cloud._draft_text('{"text":"One"},{"text":"Two"}'), 'One\n\nTwo')

    def test_generation_consumes_upstream_deltas(self):
        stream=Mock()
        stream.__enter__=Mock(return_value=stream)
        stream.__exit__=Mock(return_value=False)
        raw='{"status":"clarify","question":"Which idea?","claims":[]}'
        stream.__iter__=Mock(return_value=iter([
            SimpleNamespace(type='response.output_text.delta',delta=raw[:36]),
            SimpleNamespace(type='response.output_text.delta',delta=raw[36:]),
        ]))
        stream.get_final_response.return_value=SimpleNamespace(status='completed',output_text=raw)
        fake=SimpleNamespace(responses=SimpleNamespace(stream=Mock(return_value=stream)))
        drafts=[]
        with patch('cloud.client',return_value=fake):
            result=cloud.generate('prompt',{},on_draft=drafts.append)
        self.assertEqual(result['question'],'Which idea?')
        self.assertEqual(drafts[-1],'Which idea?')
        self.assertGreater(len(drafts),1)
        self.assertEqual(fake.responses.stream.call_args.kwargs['reasoning'],{'effort':'low'})

    def test_grounded_generation_requests_strict_source_bound_schema(self):
        raw='{"status":"answer","question":"","claims":[]}'
        create=Mock(return_value=SimpleNamespace(status='completed',output_text=raw))
        fake=SimpleNamespace(responses=SimpleNamespace(create=create))
        payload={'passages':[{'id':'gita:1:1','text':'Canonical text'}],'response_mode':'grounded_answer'}
        with patch('cloud.client',return_value=fake):
            cloud.generate('Instructions',payload)
        output_format=create.call_args.kwargs['text']['format']
        self.assertEqual(output_format['type'],'json_schema')
        self.assertTrue(output_format['strict'])
        schema=output_format['schema']
        self.assertEqual(set(schema['properties']['status']['enum']),{'answer','abstain'})
        self.assertEqual(schema['properties']['claims']['items']['properties']['id']['enum'],['gita:1:1'])

    def test_azure_greeting_never_initializes_cloud(self):
        passage=kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','A source passage.')
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)), patch('kavi.graph_build',return_value=kavi.nx.DiGraph()):
            with patch('cloud.Cloud',side_effect=AssertionError('network on greeting')):
                engine=kavi.Kavi([passage],'azure',prepare_cloud=False)
                result=engine.ask('Hello')
        self.assertIn('Hello',result['answer'])

    def test_punctuated_greetings_skip_retrieval_and_generation(self):
        passage=kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','A source passage.')
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)), patch('kavi.graph_build',return_value=kavi.nx.DiGraph()):
            engine=kavi.Kavi([passage],'azure',prepare_cloud=False)
            with patch('cloud.Cloud',side_effect=AssertionError('greetings must stay local')), patch('cloud.generate',side_effect=AssertionError('greetings must stay local')):
                for question in ('hey,','Hi, Kavi!','hello…','HEY，','Good morning,','  hello!  '):
                    with self.subTest(question=question):
                        result=engine.ask(question)
                        self.assertTrue(result['answer'].startswith('Hello!'))
                        self.assertEqual(result['citations'],[])
                self.assertIn("You're welcome",engine.ask('Thanks, Kavi…')['answer'])
                self.assertIn("I'm here",engine.ask('How are you,')['answer'])
        for question in ('Hey, how can I deal with anger?', 'Hello, what does the Gita say about duty?', 'thanks for explaining duty'):
            with self.subTest(question=question):
                self.assertFalse(kavi.Kavi._is_greeting(question))

    def test_conversation_router_skips_cloud_for_smalltalk_and_clarification(self):
        passage=kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','A source passage.')
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)), patch('kavi.graph_build',return_value=kavi.nx.DiGraph()):
            engine=kavi.Kavi([passage],'azure',prepare_cloud=False)
            engine.retrieve=Mock(side_effect=AssertionError('unexpected retrieval'))
            with patch('cloud.generate',side_effect=AssertionError('unexpected generation')):
                for question in ('hey,','Hey there!','Namaste,','thx!','How are you doing?',
                                 'What can you do?','Who are you?','Bye!', 'help me,'):
                    with self.subTest(question=question):
                        result=engine.ask(question,conversation_id='routing-test')
                        self.assertFalse(result['abstained'])
                        self.assertEqual(result['citations'],[])
                self.assertIn('What situation',result['answer'])
            engine.retrieve.assert_not_called()
        for question in ('Hey, how can I deal with anger?', 'What can you do about anger?',
                         'Who are you quoting about duty?', 'I feel lost', 'tell me more'):
            with self.subTest(question=question):
                self.assertEqual(kavi.Kavi._conversation_intent(question),'retrieve')

    def test_web_retrieval_does_not_prepare_or_ingest(self):
        passage=kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','A source passage.')
        fake=Mock()
        fake.namespace_for.return_value='existing-namespace'
        fake.scores.return_value=[0.8]
        with tempfile.TemporaryDirectory() as tmp, patch.object(kavi,'ROOT',Path(tmp)), patch('kavi.graph_build',return_value=kavi.nx.DiGraph()):
            with patch('cloud.Cloud',return_value=fake):
                engine=kavi.Kavi([passage],'azure',prepare_cloud=False)
                self.assertEqual(engine._vector_scores('attention').tolist(),[0.8])
        fake.prepare.assert_not_called()
        self.assertEqual(fake.namespace,'existing-namespace')

    def test_stream_delivers_draft_before_checked_final(self):
        final={'answer':'Checked answer [1]','citations':[{'quote':'Exact quote'}],
               'related_ideas':[],'abstained':False}
        fake=Mock()
        def ask(*args,**kwargs):
            kwargs['on_event']('draft',{'text':'Provisional'})
            kwargs['on_event']('status',{'message':'Checking sources'})
            return final
        fake.ask.side_effect=ask
        async def consume():
            response=await app.ask_stream(app.Question(question='A question'))
            return await asyncio.wait_for(_collect(response),timeout=3)
        with patch.object(app,'engine',return_value=fake):
            frames=asyncio.run(consume())
        self.assertIn('event: draft',frames[1])
        self.assertIn('event: done',frames[-1])
        payload=json.loads(frames[-1].split('data: ',1)[1])
        self.assertEqual(payload['citations'],final['citations'])
        self.assertIn('elapsed_ms',payload)

    def test_stream_failure_is_terminal_error_without_success(self):
        fake=Mock()
        fake.ask.side_effect=RuntimeError('private provider details')
        async def consume():
            response=await app.ask_stream(app.Question(question='A question'))
            return ''.join(await asyncio.wait_for(_collect(response),timeout=3))
        with patch.object(app,'engine',return_value=fake), patch('app.logging.exception'):
            frames=asyncio.run(consume())
        self.assertIn('event: error',frames)
        self.assertNotIn('private provider details',frames)
        self.assertNotIn('event: done',frames)

    def test_stream_validation_failure_explains_discarded_draft(self):
        fake=Mock()
        fake.ask.side_effect=cloud.GenerationResponseError('Private internal validation details')
        async def consume():
            response=await app.ask_stream(app.Question(question='A neutral question'))
            return ''.join(await asyncio.wait_for(_collect(response),timeout=3))
        with patch.object(app,'engine',return_value=fake),patch('app.logging.exception'):
            frames=asyncio.run(consume())
        self.assertIn('event: error',frames)
        self.assertIn('could not verify this draft',frames)
        self.assertNotIn('Private internal',frames)
        self.assertNotIn('enough support',frames)

    def test_source_route_returns_canonical_text_and_edition(self):
        source=kavi.Passage('gita:1:1','Bhagavad Gita',1,'1','Canonical text')
        with patch.object(app,'engine',return_value=SimpleNamespace(byid={source.id:source})):
            result=app.passage(source.id)
        self.assertEqual(result['text'],source.text)
        self.assertEqual(result['edition_url'],'https://www.gutenberg.org/ebooks/2388')


if __name__=='__main__':
    unittest.main()
