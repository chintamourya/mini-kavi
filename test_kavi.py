import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app as app_module
import evaluate as evaluate_module
import kavi as kavi_module
from kavi import parse,Kavi,Passage,validate_passages
from cloud import (
    Cloud,
    GenerationResponseError,
    azure_api_base_url,
    embedding_text,
    generate,
    passage_metadata,
    retry_call,
    verify_claims,
)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {
            key: (kavi_module.ROOT/'data'/'raw'/f'{key}.txt').read_text(encoding='utf-8-sig')
            for key in ('gita','meditations','dhammapada')
        }

    def test_parse(self):
        self.assertEqual(parse('gita','CHAPTER I\nA line\nHERE ENDETH CHAPTER I')[0].text,'A line')
        self.assertEqual(parse('meditations','BOOK IV.\n3. Text here.\n4. More.')[0].id,'meditations:4:3')
        self.assertEqual(parse('dhammapada','Chapter XVII. Anger\n223. Some text.')[0].id,'dhammapada:17:223')

    def test_actual_gita_keeps_chapters_and_editorial_chunks(self):
        passages=parse('gita',self.raw['gita'])
        self.assertEqual({p.chapter for p in passages},set(range(1,19)))
        self.assertTrue(all(p.section.isdigit() for p in passages))
        for chapter in range(1,19):
            chunks=[p for p in passages if p.chapter==chapter]
            self.assertEqual(
                [int(p.section) for p in chunks],
                list(range(1,len(chunks)+1)),
            )
            for previous,current in zip(chunks,chunks[1:]):
                overlap=min(5,len(current.text.splitlines()))
                self.assertEqual(
                    previous.text.splitlines()[-overlap:],
                    current.text.splitlines()[:overlap],
                )
            self.assertTrue(all(len(p.text.splitlines())<=20 for p in chunks))
        corpus='\n'.join(p.text for p in passages)
        self.assertIn('Ranged thus for battle on the sacred plain--',corpus)
        self.assertNotRegex(corpus,r'FN#\d+|PREFACE|CONTENTS|Project Gutenberg')
        self.assertNotIn('HERE ENDETH CHAPTER',corpus)

    def test_actual_meditations_recovers_book_two_section_one(self):
        passages=parse('meditations',self.raw['meditations'])
        self.assertEqual({p.chapter for p in passages},set(range(1,13)))
        for chapter in range(1,13):
            sections=[
                int(n)
                for p in passages if p.chapter==chapter
                for n in p.section.split('-')
            ]
            self.assertEqual(sections,list(range(1,max(sections)+1)))
        first=next(p for p in passages if p.chapter==2 and p.section=='1')
        second=next(p for p in passages if p.chapter==2 and p.section=='2')
        self.assertTrue(first.text.startswith('Begin the morning by saying to thyself'))
        self.assertTrue(second.text.startswith('Whatever this is that I am'))
        corpus='\n'.join(p.text for p in passages)
        self.assertNotRegex(corpus,r'BIOGRAPHICAL SKETCH|THE PHILOSOPHY OF MARCUS|Project Gutenberg')
        self.assertNotIn('[1]',corpus)

    def test_actual_dhammapada_has_complete_grouped_verse_coverage(self):
        passages=parse('dhammapada',self.raw['dhammapada'])
        self.assertEqual({p.chapter for p in passages},set(range(1,27)))
        verses=[
            int(n)
            for p in passages
            for n in p.section.split('-')
        ]
        self.assertEqual(verses,list(range(1,424)))
        grouped=[p.section for p in passages if '-' in p.section]
        self.assertEqual(
            grouped,
            ['58-59','87-88','104-105','153-154','195-196','229-230','256-257','268-269','271-272'],
        )
        corpus='\n'.join(p.text for p in passages)
        self.assertIn('All that we are is the result of what we have thought',corpus)
        self.assertNotRegex(corpus,r'TABLE OF CONTENTS|introduction, notes and index|Project Gutenberg')

    def test_validation_rejects_duplicate_ids(self):
        passage=Passage('gita:1:1','Bhagavad Gita',1,'1','A source passage.')
        with self.assertRaisesRegex(ValueError,'Duplicate passage IDs'):
            validate_passages([passage,passage])

    def test_embedding_text_is_contextual_but_citation_text_is_unchanged(self):
        passage=Passage(
            'gita:2:1',
            'Bhagavad Gita',
            2,
            '1',
            'Do thy duty without attachment.',
        )
        text=embedding_text(passage)
        self.assertIn('Book title: Bhagavad Gita',text)
        self.assertIn('Chapter title: The Book of Doctrines',text)
        self.assertIn('Editorial passage number: 1',text)
        self.assertTrue(text.endswith('Original passage:\n'+passage.text))
        self.assertEqual(passage.text,'Do thy duty without attachment.')

    def test_namespace_fingerprint_accounts_for_deployment_and_text(self):
        cloud=Cloud.__new__(Cloud)
        cloud.endpoint='https://resource.example/'
        cloud.model='embedding-deployment-a'
        cloud.dim=1536
        cloud.namespace_prefix='passages-v1'
        passage=Passage('gita:2:1','Bhagavad Gita',2,'1','Original words.')
        original=cloud.namespace_for([passage])
        cloud.model='embedding-deployment-b'
        self.assertNotEqual(original,cloud.namespace_for([passage]))
        cloud.model='embedding-deployment-a'
        changed=Passage('gita:2:1','Bhagavad Gita',2,'1','Changed words.')
        self.assertNotEqual(original,cloud.namespace_for([changed]))

    def test_azure_response_endpoint_normalizes_to_api_root(self):
        with patch.dict(
            'os.environ',
            {'AZURE_OPENAI_BASE_URL':'https://resource.example/openai/v1/responses'},
        ):
            self.assertEqual(
                azure_api_base_url(),
                'https://resource.example/openai/v1/',
            )

    def test_cloud_embedding_checks_actual_vector_dimension(self):
        class Embeddings:
            def __init__(self,vector):
                self.vector=vector
                self.arguments=None

            def create(self,**kwargs):
                self.arguments=kwargs
                return SimpleNamespace(data=[
                    SimpleNamespace(index=0,embedding=self.vector),
                ])

        cloud=Cloud.__new__(Cloud)
        cloud.model='deployment'
        cloud.dim=3
        embeddings=Embeddings([0.1,0.2,0.3])
        cloud.client=SimpleNamespace(embeddings=embeddings)
        self.assertEqual(cloud.embed(['text']),[[0.1,0.2,0.3]])
        self.assertEqual(embeddings.arguments['model'],'deployment')
        self.assertEqual(embeddings.arguments['dimensions'],3)
        cloud.client=SimpleNamespace(embeddings=Embeddings([0.1,0.2]))
        with self.assertRaisesRegex(ValueError,'configured dimension is 3'):
            cloud.embed(['text'])

    def test_retry_call_retries_only_transient_failures(self):
        class TemporaryFailure(Exception):
            status_code=503

        calls=[]

        def eventually_succeeds():
            calls.append(None)
            if len(calls)==1:
                raise TemporaryFailure()
            return 'ok'

        with patch('cloud.time.sleep'):
            self.assertEqual(retry_call(eventually_succeeds), 'ok')
        self.assertEqual(len(calls),2)

    def test_prepare_reuses_valid_cached_vector_ids(self):
        class FakeIndex:
            def __init__(self,ids):
                self.ids=set(ids)
                self.upserts=[]

            def list_paginated(self,limit,namespace,pagination_token):
                self.asserted_limit=limit
                return SimpleNamespace(
                    vectors=[SimpleNamespace(id=value) for value in sorted(self.ids)],
                    pagination=None,
                )

            def upsert(self,namespace,vectors,show_progress):
                self.upserts.extend(vectors)
                self.ids.update(item['id'] for item in vectors)

            def describe_index_stats(self):
                return SimpleNamespace(namespaces={
                    cloud.namespace:SimpleNamespace(vector_count=len(self.ids)),
                })

        passages=[
            Passage(f'gita:2:{n}','Bhagavad Gita',2,str(n),f'Passage {n}.')
            for n in range(1,4)
        ]
        cloud=Cloud.__new__(Cloud)
        cloud.endpoint='https://resource.example/openai/v1/'
        cloud.model='deployment'
        cloud.dim=3
        cloud.namespace_prefix='passages-v1'
        cloud.namespace=None
        cloud.index=FakeIndex({passages[0].id})
        cloud.embed=Mock(side_effect=lambda texts:[[0.1,0.2,0.3] for _ in texts])

        cloud.prepare(passages)
        self.assertEqual(cloud.index.asserted_limit,100)
        self.assertEqual(
            [item['id'] for item in cloud.index.upserts],
            [passages[1].id,passages[2].id],
        )
        self.assertEqual(
            cloud.embed.call_args.args[0],
            [embedding_text(p) for p in passages[1:]],
        )
        cloud.embed.reset_mock()
        cloud.prepare(passages)
        cloud.embed.assert_not_called()

    def test_graph(self):
        p=[Passage('gita:2:1','Bhagavad Gita',2,'1','Do thy duty without attachment.'),Passage('meditations:4:3','Meditations',4,'3','Be content with what happens.'),Passage('dhammapada:1:5','Dhammapada',1,'5','Hatred ceases by love.')]
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(p,'tfidf')
                self.assertTrue(k.g.has_edge('gita:2:1','c:detachment')); self.assertTrue(k.g.has_edge('c:detachment','q:anxiety')); self.assertTrue(k.g.has_edge('c:detachment','c:acceptance')); self.assertTrue(k.g.has_edge('r:focus on action','q:anxiety')); self.assertEqual(len(k.retrieve('career worry')),3); self.assertTrue(k.related([p[0]],p))
                self.assertFalse(k.g.has_edge('dhammapada:1:5','c:anger'))
                teaching=k.g.edges['gita:2:1','c:detachment']
                self.assertEqual(teaching['extraction_method'],'controlled_regex')
                self.assertEqual(teaching['verification'],'keyword_candidate')
                self.assertEqual(teaching['evidence'],'attachment')
                self.assertEqual(
                    k.g.edges['c:detachment','q:anxiety']['provenance'],
                    'curated_interpretive',
                )

    def _retrieval_fixture(self):
        fillers=[
            Passage(
                f'gita:1:{number}',
                'Bhagavad Gita',
                1,
                str(number),
                'A quiet river flows through a field.',
            )
            for number in range(1,43)
        ]
        source=Passage(
            'gita:99:1',
            'Bhagavad Gita',
            99,
            '1',
            'Guard thy thoughts, and keep the restless mind in check.',
        )
        target=Passage(
            'meditations:12:400',
            'Meditations',
            12,
            '400',
            'Contemplation brings quiet attention.',
        )
        return fillers+[source,target],source,target

    def test_graph_retrieval_uses_one_hop_and_prioritizes_direct_matches(self):
        passages,source,target=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                with patch.object(
                    k,
                    '_vector_scores',
                    return_value=kavi_module.np.zeros(len(passages)),
                ):
                    results=k.retrieve('guard thy thoughts',k=50,debug=True)
                    debug=k.last_debug
                    no_graph=k.retrieve(
                        'guard thy thoughts',
                        graph=False,
                        k=50,
                        debug=True,
                    )

        vector_ids={item['id'] for item in debug['vector_candidates']}
        graph_ranks={item['id']:item['rank'] for item in debug['graph_candidates']}
        graph_candidates={item['id']:item for item in debug['graph_candidates']}
        self.assertNotIn(source.id,vector_ids)
        self.assertNotIn(target.id,vector_ids)
        self.assertIn(source.id,graph_ranks)
        self.assertIn(target.id,graph_ranks)
        self.assertTrue(graph_candidates[source.id]['direct'])
        self.assertFalse(graph_candidates[target.id]['direct'])
        self.assertLess(graph_ranks[source.id],graph_ranks[target.id])
        self.assertIn(target.id,{p.id for p in results})
        self.assertFalse(debug['matched_problems'])
        self.assertEqual(debug['matched_concepts'],['mental discipline'])
        self.assertEqual(debug['graph_traversal_paths'][1]['path'][0]['relationship'],'RELATED_TO')
        target_rank=next(item for item in debug['final_ranks'] if item['id']==target.id)
        expected_score=0.7/(20+graph_ranks[target.id])
        self.assertAlmostEqual(target_rank['score'],expected_score)
        self.assertEqual(len(no_graph),40)
        self.assertFalse(k.last_debug['graph_candidates'])

    def test_related_ideas_search_beyond_candidates_and_quote_cross_book_support(self):
        passages,source,target=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                with patch.object(
                    k,
                    '_vector_scores',
                    return_value=kavi_module.np.zeros(len(passages)),
                ):
                    k.retrieve('guard thy thoughts',k=5)
                    ideas=k.related([source],candidates=[],query='guard thy thoughts')

        self.assertEqual(len(ideas),1)
        self.assertEqual(ideas[0]['concept'],'meditation')
        self.assertEqual(ideas[0]['passage_id'],target.id)
        self.assertEqual(ideas[0]['book'],'Meditations')
        self.assertEqual(ideas[0]['location_type'],'section')
        self.assertEqual(ideas[0]['quote'],'Contemplation brings quiet attention.')
        self.assertEqual(
            [step['relationship'] for step in ideas[0]['path']],
            ['TEACHES','RELATED_TO','TEACHES'],
        )
        self.assertEqual(ideas[0]['path'][-1]['traversed'],'reverse')

    def test_debug_cli_keeps_diagnostics_separate_from_json(self):
        passages,_,_=self._retrieval_fixture()
        stdout=io.StringIO()
        stderr=io.StringIO()
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(kavi_module,'ROOT',Path(temp_dir)),
                patch.object(kavi_module,'load',return_value=passages),
                patch.object(
                    sys,
                    'argv',
                    [
                        'kavi.py',
                        'guard thy thoughts',
                        '--backend',
                        'tfidf',
                        '--retrieve-only',
                        '--debug-retrieval',
                    ],
                ),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                kavi_module.main()
        self.assertIsInstance(json.loads(stdout.getvalue()),list)
        diagnostics=json.loads(stderr.getvalue())
        self.assertIn('vector_candidates',diagnostics)
        self.assertIn('graph_traversal_paths',diagnostics)

    def test_ask_without_graph_skips_related_idea_retrieval(self):
        source=Passage(
            'gita:2:1',
            'Bhagavad Gita',
            2,
            '1',
            'A restless mind. The first citation sentence contains enough words. '
            'The second citation sentence also contains enough words.',
        )
        target=Passage(
            'meditations:12:400',
            'Meditations',
            12,
            '400',
            'Contemplation brings quiet attention.',
        )
        claim=' '.join(['A grounded claim stays close to the passage wording.']*5)
        generated={
            'status':'answer',
            'claims':[
                {
                    'text':claim,
                    'id':source.id,
                    'quote':'The first citation sentence contains enough words.',
                    'book':'Invented metadata must be ignored.',
                },
                {
                    'text':claim,
                    'id':source.id,
                    'quote':'The second citation sentence also contains enough words.',
                },
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi([source,target],'tfidf')
                k.retrieve=Mock(return_value=[source])
                k.related=Mock(side_effect=AssertionError('related retrieval must be disabled'))
                with patch('cloud.generate',return_value=generated):
                    with patch('cloud.verify_claims',return_value=True):
                        result=k.ask('question',graph=False)
        self.assertFalse(result['abstained'])
        self.assertEqual(result['related_ideas'],[])
        k.related.assert_not_called()
        self.assertEqual(len(result['citations']),2)
        self.assertEqual(result['citations'][0]['book'],'Bhagavad Gita')
        self.assertEqual(result['citations'][0]['chapter'],2)
        self.assertEqual(result['citations'][0]['chunk_id'],source.id)
        self.assertIsNone(result['citations'][0]['verse'])

    def _valid_answer_payload(self,source,target,third=None):
        first_claim=(
            'The cited passage emphasizes attention as a discipline, and applying '
            'that idea to a present concern is an interpretation rather than a '
            'quotation from the ancient text.'
        )*2
        second_claim=(
            'The Meditations passage frames contemplation as a practice; it does '
            'not promise that reflection will remove every difficulty or guarantee '
            'a particular outcome.'
        )*2
        answer={
            'status':'answer',
            'claims':[
                {
                    'text':first_claim,
                    'id':source.id,
                    'quote':'Guard   thy thoughts',
                },
                {
                    'text':second_claim,
                    'id':target.id,
                    'quote':'Contemplation brings quiet attention.',
                },
            ],
        }
        if third is not None:
            answer['claims'].append({
                'text':(
                    'The Dhammapada describes taming the mind as difficult, yet says '
                    'a tamed mind brings happiness; this is its teaching, not a '
                    'medical promise. Interpretation: attending to thoughts may '
                    'offer a philosophical perspective.'
                ),
                'id':third.id,
                'quote':'tame the mind',
            })
        return answer

    def test_ask_validates_claims_and_restores_canonical_metadata_and_quotes(self):
        passages,source,target=self._retrieval_fixture()
        third=Passage(
            'dhammapada:3:35',
            'Dhammapada',
            3,
            '35',
            'It is good to tame the mind, which is difficult to hold in and flighty.',
        )
        answer=self._valid_answer_payload(source,target,third)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages+[third],'tfidf')
                k.retrieve=Mock(return_value=[source,target,third])
                with patch('cloud.generate',return_value=answer):
                    with patch('cloud.verify_claims',return_value=True) as verifier:
                        result=k.ask('How can I steady my thoughts?',graph=False)

        self.assertFalse(result['abstained'])
        self.assertEqual(len(result['citations']),3)
        self.assertTrue(80<=len(result['answer'].split())<=150)
        self.assertEqual(result['citations'][0]['quote'],'Guard thy thoughts')
        self.assertEqual(result['citations'][1]['quote'],'Contemplation brings quiet attention.')
        self.assertEqual(result['citations'][0]['book'],'Bhagavad Gita')
        self.assertEqual(result['citations'][0]['chapter'],99)
        self.assertEqual(result['citations'][0]['section'],'1')
        self.assertEqual(result['citations'][0]['location_type'],'editorial passage')
        self.assertEqual(result['citations'][1]['book'],'Meditations')
        self.assertEqual(result['citations'][1]['location_type'],'section')
        self.assertEqual(result['citations'][2]['book'],'Dhammapada')
        self.assertEqual(result['citations'][2]['chapter'],3)
        self.assertEqual(result['citations'][2]['section'],'35')
        self.assertEqual(result['citations'][2]['verse'],'35')
        self.assertEqual(result['citations'][2]['location_type'],'verse')
        self.assertEqual(verifier.call_count,1)
        self.assertEqual(verifier.call_args.args[1][0]['passage_text'],source.text)

    def test_generation_claim_count_matches_two_to_four_citation_contract(self):
        for count in (2,3,4):
            claims=[
                {'text':f'Claim {index}.','id':f'passage:{index}','quote':'source quote'}
                for index in range(count)
            ]
            status,parsed=Kavi._parse_generation_result({
                'status':'answer',
                'claims':claims,
            })
            self.assertEqual(status,'answer')
            self.assertEqual(len(parsed),count)

        for count in (1,5):
            with self.subTest(count=count),self.assertRaisesRegex(
                GenerationResponseError,
                '2-4 claims',
            ):
                Kavi._parse_generation_result({
                    'status':'answer',
                    'claims':[
                        {'text':f'Claim {index}.','id':f'passage:{index}','quote':'source quote'}
                        for index in range(count)
                    ],
                })

    def test_kavi_rejects_unconfigured_embedding_backends(self):
        with self.assertRaisesRegex(ValueError,"backend must be 'azure' or 'tfidf'"):
            Kavi([],backend='dense')

    def test_ask_retries_invalid_quotation_once_then_abstains(self):
        passages,source,target=self._retrieval_fixture()
        invalid=self._valid_answer_payload(source,target)
        invalid['claims'][0]['quote']='An invented sentence from the source.'
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=[source,target])
                with patch('cloud.generate',side_effect=[invalid,invalid]) as generate:
                    with patch('cloud.verify_claims') as verifier:
                        result=k.ask('How can I steady my thoughts?',graph=False)
        self.assertTrue(result['abstained'])
        self.assertEqual(generate.call_count,2)
        verifier.assert_not_called()
        self.assertEqual(
            result['answer'],
            'I could not find enough support in these three books to answer that reliably.',
        )

    def test_ask_retries_invalid_passage_id_once_then_abstains(self):
        passages,source,target=self._retrieval_fixture()
        invalid=self._valid_answer_payload(source,target)
        invalid['claims'][0]['id']='not-a-supplied-passage'
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=[source,target])
                with patch('cloud.generate',side_effect=[invalid,invalid]) as generate:
                    result=k.ask('How can I steady my thoughts?',graph=False)
        self.assertTrue(result['abstained'])
        self.assertEqual(generate.call_count,2)

    def test_semantically_unsupported_claims_get_one_regeneration(self):
        passages,source,target=self._retrieval_fixture()
        answer=self._valid_answer_payload(source,target)
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=[source,target])
                with patch('cloud.generate',side_effect=[answer,answer]) as generate:
                    with patch('cloud.verify_claims',return_value=False) as verifier:
                        result=k.ask('How can I steady my thoughts?',graph=False)
        self.assertTrue(result['abstained'])
        self.assertEqual(generate.call_count,2)
        self.assertEqual(verifier.call_count,2)

    def test_unsupported_generation_is_a_refusal_not_a_model_error(self):
        passages,source,target=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=[source,target])
                with patch(
                    'cloud.generate',
                    return_value={'status':'abstain','claims':[]},
                ):
                    with patch('cloud.verify_claims') as verifier:
                        result=k.ask('Which stock should I buy tomorrow?',graph=False)
        self.assertEqual(
            result,
            {
                'answer':'I could not find enough support in these three books to answer that reliably.',
                'citations':[],
                'related_ideas':[],
                'abstained':True,
            },
        )
        verifier.assert_not_called()

    def test_specific_future_guarantees_are_not_reframed_as_advice(self):
        passages,_,_=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock()
                with patch('cloud.generate') as generation:
                    result=k.ask(
                        'Does the Gita guarantee I will pass my interview tomorrow?',
                    )
        self.assertTrue(result['abstained'])
        self.assertEqual(result['citations'],[])
        k.retrieve.assert_not_called()
        generation.assert_not_called()

    def test_malformed_generation_retries_then_raises(self):
        passages,source,target=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=[source,target])
                with patch('cloud.generate',return_value=None) as generate:
                    with self.assertRaises(GenerationResponseError):
                        k.ask('How can I steady my thoughts?',graph=False)
        self.assertEqual(generate.call_count,2)

    def test_generation_infrastructure_errors_are_not_abstentions(self):
        passages,source,target=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=[source,target])
                with patch('cloud.generate',side_effect=TimeoutError('service unavailable')):
                    with self.assertRaises(TimeoutError):
                        k.ask('How can I steady my thoughts?',graph=False)

    def test_cloud_generation_rejects_malformed_json(self):
        response=SimpleNamespace(status='completed',output_text='not-json')
        create=Mock(return_value=response)
        fake_client=SimpleNamespace(
            responses=SimpleNamespace(create=create),
        )
        with patch('cloud.client',return_value=fake_client):
            with self.assertRaisesRegex(GenerationResponseError,'malformed JSON'):
                generate('instructions',{'question':'test'})
        request=json.loads(create.call_args.kwargs['input'])
        self.assertEqual(request['_required_output_format'],'json')

    def test_semantic_verifier_checks_all_pairs_in_one_request(self):
        claims=[
            {
                'claim':'A supported claim.',
                'passage_id':'gita:2:1',
                'book':'Bhagavad Gita',
                'passage_text':'A passage with a supported quotation.',
                'quote':'supported quotation',
            },
            {
                'claim':'A second supported claim.',
                'passage_id':'meditations:4:3',
                'book':'Meditations',
                'passage_text':'Another passage with evidence.',
                'quote':'passage with evidence',
            },
        ]
        history=[{'role':'user','content':'Earlier context.'}]
        with patch(
            'cloud.generate',
            return_value={
                'checks':[
                    {'index':0,'supported':True},
                    {'index':1,'supported':True},
                ],
            },
        ) as generation:
            self.assertTrue(verify_claims('Current question',claims,history))
        generation.assert_called_once()
        self.assertEqual(generation.call_args.args[1]['claims'],claims)
        self.assertEqual(generation.call_args.args[1]['conversation'],history)

    def test_semantic_verifier_rejects_malformed_checks(self):
        with patch('cloud.generate',return_value={'checks':[{'index':0,'supported':'yes'}]}):
            with self.assertRaisesRegex(GenerationResponseError,'malformed checks'):
                verify_claims('Question',[{'claim':'Claim'}])

    def test_semantic_verifier_can_return_reviewable_rationales(self):
        response={
            'checks':[{
                'index':0,
                'supported':True,
                'rationale':'The quotation states the same teaching as the claim.',
            }],
        }
        with patch('cloud.generate',return_value=response):
            checks=verify_claims(
                'Question',
                [{'claim':'Claim'}],
                include_rationale=True,
            )
        self.assertEqual(checks,response['checks'])

    def test_evaluation_gold_is_frozen_to_actual_raw_passages(self):
        gold=evaluate_module.freeze_gold(kavi_module.load())
        self.assertEqual(len(gold),15)
        self.assertEqual(
            {group:sum(row['group']==group for row in gold) for group in ('direct','life','out')},
            {'direct':5,'life':5,'out':5},
        )
        self.assertTrue(all(
            label['evidence']
            for row in gold
            for label in row['expected_evidence']
        ))

    def test_greeting_clarification_and_followup_use_session_memory(self):
        passages,_,_=self._retrieval_fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(kavi_module,'ROOT',Path(temp_dir)):
                k=Kavi(passages,'tfidf')
                k.retrieve=Mock(return_value=passages[:2])
                with patch('cloud.generate') as generate:
                    greeting=k.ask('Hello!',conversation_id='test-session')
                    thanks=k.ask('Thanks!',conversation_id='test-session')
                    followup_without_context=k.ask(
                        'What about that?',
                        conversation_id='test-session',
                    )
                    self.assertFalse(greeting['abstained'])
                    self.assertIn("You're welcome",thanks['answer'])
                    self.assertFalse(followup_without_context['abstained'])
                    self.assertEqual(len(followup_without_context['citations']),0)
                    generate.assert_not_called()
                    self.assertEqual(k.retrieve.call_count,0)

                    generate.side_effect=[
                        {'status':'abstain','claims':[]},
                        {
                            'status':'clarify',
                            'question':'Which part of that experience would you like to explore?',
                            'claims':[],
                        },
                    ]
                    k.ask(
                        'I keep replaying an insult and cannot let go.',
                        conversation_id='test-session',
                    )
                    clarified=k.ask(
                        'How can I let go of that?',
                        conversation_id='test-session',
                    )
        self.assertEqual(k.retrieve.call_args.args[0],
                         'I keep replaying an insult and cannot let go.\nHow can I let go of that?')
        self.assertEqual(generate.call_args.args[1]['conversation'][-2]['content'],
                         'I keep replaying an insult and cannot let go.')
        self.assertIn('Which part',clarified['answer'])
        self.assertEqual(len(clarified['citations']),0)

    def test_api_forwards_conversation_id_without_changing_response_shape(self):
        response_body={
            'answer':'Hello.',
            'citations':[],
            'related_ideas':[],
            'abstained':False,
        }
        fake_engine=Mock()
        fake_engine.ask.return_value=response_body
        body=app_module.Question(
            question='Hello',
            graph=True,
            conversation_id='browser-tab-1',
        )
        with patch.object(app_module,'engine',return_value=fake_engine):
            response=app_module.ask(body)
        self.assertEqual(response,response_body)
        fake_engine.ask.assert_called_once_with(
            'Hello',
            True,
            conversation_id='browser-tab-1',
            semantic_route=True,
        )

    def test_pinecone_metadata_uses_source_location(self):
        gita=passage_metadata(Passage('gita:2:1','Bhagavad Gita',2,'1','Text'))
        dhammapada=passage_metadata(Passage('dhammapada:17:223','Dhammapada',17,'223','Text'))
        self.assertEqual(gita['chunk_id'],'gita:2:1')
        self.assertEqual(gita['book_key'],'gita')
        self.assertEqual(gita['location_type'],'editorial passage')
        self.assertEqual(dhammapada['location_type'],'verse')
        self.assertEqual(dhammapada['section'],'223')
        self.assertNotIn('text',gita)
        self.assertNotIn('translator',gita)
if __name__=='__main__': unittest.main()
