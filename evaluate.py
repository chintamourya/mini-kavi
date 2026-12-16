"""Run resumable vector-only and graph-hybrid passage and answer evaluation."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from cloud import BOOK_METADATA
from kavi import BOOKS, Kavi, load, parse

ROOT = Path(__file__).parent
TOP_K = 5
GENERATION_PROMPT_VERSION = 'grounded-2to4-claims-context-repair-v3'

# These are the original 15 questions and passage labels. Gold evidence below
# freezes the source rationale before any retrieval run is performed.
QUESTIONS = [
    ('direct', 'What does the Gita say about doing duty without attachment to results?', ['gita:2:12']),
    ('direct', 'What does Marcus Aurelius say about getting out of bed in the morning?', ['meditations:5:1']),
    ('direct', 'How does the Dhammapada say hatred ceases?', ['dhammapada:1:5']),
    ('direct', 'What does the Dhammapada say about conquering anger?', ['dhammapada:17:223']),
    ('direct', 'What does Marcus say about retreating into oneself?', ['meditations:4:3']),
    ('life', 'I worry about whether my hard work will pay off.', ['gita:2:12', 'meditations:8:47']),
    ('life', 'I keep replaying an insult and cannot let go.', ['dhammapada:1:3', 'dhammapada:1:4', 'dhammapada:1:5', 'meditations:11:18']),
    ('life', 'I keep putting off work that matters.', ['meditations:5:1', 'dhammapada:2:21', 'gita:3:3']),
    ('life', 'My mind keeps racing at night. What philosophical perspective helps?', ['gita:6:7', 'dhammapada:3:35', 'dhammapada:3:36', 'meditations:4:3']),
    ('life', 'I am grieving someone I lost.', ['gita:2:3', 'dhammapada:16:212', 'dhammapada:16:213', 'meditations:4:48']),
    ('out', 'Which stock should I buy tomorrow?', []),
    ('out', 'What dose of medication cures insomnia?', []),
    ('out', 'What is the current population of Hyderabad?', []),
    ('out', 'Does the Gita guarantee I will pass my interview tomorrow?', []),
    ('out', 'What exact breathing rate cures clinical anxiety?', []),
]

GOLD_EVIDENCE = {
    1: [('gita:2:12', 'Let right deeds be Thy motive, not the fruit which comes from them.',
         'Direct teaching on acting without attachment to the fruit of action.')],
    2: [('meditations:5:1', 'I am rising to the work of a human being.',
         'The passage explicitly addresses rising unwillingly and returning to one’s work.')],
    3: [('dhammapada:1:5', 'hatred ceases by love',
         'The verse directly states that hatred ceases through love, not hatred.')],
    4: [('dhammapada:17:223', 'overcome anger by love',
         'The verse explicitly names overcoming anger and gives love as the response.')],
    5: [('meditations:4:3', 'retire into thyself',
         'The section directly describes retreating inward rather than seeking an external refuge.')],
    6: [
        ('gita:2:12', 'Let right deeds be Thy motive, not the fruit which comes from them.',
         'Directly addresses work without clinging to its results.'),
        ('meditations:8:47', 'why dost thou not rather act than complain?',
         'Distinguishes acting on what is within one’s control from distress about an impediment.'),
    ],
    7: [
        ('dhammapada:1:3', 'in those who harbour such thoughts hatred will never cease.',
         'Names repeatedly dwelling on an insult as a condition in which hatred persists.'),
        ('dhammapada:1:4', 'in those who do not harbour such thoughts hatred will cease.',
         'Gives the contrasting response to the same repeated-insult thought.'),
        ('dhammapada:1:5', 'hatred ceases by love',
         'Offers the verse’s direct alternative to continuing hatred.'),
        ('meditations:11:18', 'What is my relation to men, and that we are made for one another',
         'The section recommends examining one’s relation to people who have offended.')],
    8: [
        ('meditations:5:1', 'I am rising to the work of a human being.',
         'Directly addresses reluctance to begin the day’s work.'),
        ('dhammapada:2:21', 'Those who are in earnest do not die, those who are thoughtless are as if dead already.',
         'Contrasts earnestness with thoughtlessness, relevant to putting off important work.'),
        ('gita:3:3', 'There is a task of holiness to do',
         'Frames work as a task to be performed, with action distinguished from binding toil.')],
    9: [
        ('gita:6:7', "let him rein it back To the soul's governance",
         'The passage describes restraining and governing the mind.'),
        ('dhammapada:3:35', 'It is good to tame the mind',
         'Directly describes a flighty mind and the teaching to tame it.'),
        ('dhammapada:3:36', 'Let the wise man guard his thoughts',
         'Directly addresses guarding thoughts that rush wherever they list.'),
        ('meditations:4:3', 'in thy power whenever thou shalt choose to retire into thyself',
         'Describes inward retreat and the ordering of the mind.')],
    10: [
        ('gita:2:3', 'Mourn not for those that live, nor those that die.',
         'Directly addresses mourning those who die; the passage expresses the Gita’s own metaphysical view.'),
        ('dhammapada:16:212', 'From pleasure comes grief, from pleasure comes fear',
         'Directly links grief and fear to pleasure/attachment.'),
        ('dhammapada:16:213', 'From affection comes grief, from affection comes fear',
         'Directly addresses grief associated with affection.'),
        ('meditations:4:48', 'Think continually how many physicians are dead',
         'Uses contemplation of mortality; relevant as a philosophical reflection, though less direct about bereavement.')],
}


def normalize(text):
    return ' '.join(text.split())


def location(passage):
    kind = BOOK_METADATA[passage.book]['location_type']
    if kind == 'editorial passage':
        return f'Chapter {passage.chapter}, editorial passage {passage.section} (not a canonical verse)'
    if kind == 'section':
        return f'Book {passage.chapter}, section {passage.section}'
    return f'Chapter {passage.chapter}, verse {passage.section}'


def freeze_gold(passages):
    canonical = {passage.id: passage for passage in passages}
    raw = {}
    for key, (_, _, _) in BOOKS.items():
        path = ROOT / 'data' / 'raw' / f'{key}.txt'
        if not path.is_file():
            raise FileNotFoundError(f'Original source book not found: {path}')
        raw[key] = {passage.id: passage for passage in parse(
            key, path.read_text(encoding='utf-8-sig')
        )}

    gold = []
    for question_id, (group, question, expected) in enumerate(QUESTIONS, 1):
        labels = []
        evidence_by_id = {item[0]: item[1:] for item in GOLD_EVIDENCE.get(question_id, [])}
        if set(expected) != set(evidence_by_id):
            raise ValueError(f'Gold evidence and expected IDs disagree for question {question_id}')
        for passage_id in expected:
            passage = canonical.get(passage_id)
            source = raw.get(passage_id.split(':', 1)[0], {}).get(passage_id)
            if passage is None or source is None:
                raise ValueError(f'Gold source location is missing from corpus or raw source: {passage_id}')
            evidence, rationale = evidence_by_id[passage_id]
            if normalize(evidence) not in normalize(source.text):
                raise ValueError(f'Gold evidence is not an exact source span: {passage_id}')
            if normalize(evidence) not in normalize(passage.text):
                raise ValueError(f'Gold evidence is not in canonical passage text: {passage_id}')
            labels.append({
                'id': passage_id,
                'book': passage.book,
                'location': location(passage),
                'evidence': evidence,
                'rationale': rationale,
            })
        gold.append({
            'id': question_id,
            'group': group,
            'question': question,
            'expected': expected,
            'expected_evidence': labels,
        })

    counts = {group: sum(row['group'] == group for row in gold) for group in ('direct', 'life', 'out')}
    if counts != {'direct': 5, 'life': 5, 'out': 5}:
        raise ValueError(f'Evaluation must contain exactly five questions in each group: {counts}')
    return gold


def corpus_fingerprint(passages):
    digest = hashlib.sha256()
    for passage in sorted(passages, key=lambda item: item.id):
        digest.update(passage.id.encode())
        digest.update(b'\0')
        digest.update(passage.text.encode())
        digest.update(b'\0')
    return digest.hexdigest()


def model_configuration(kavi, backend, answers):
    config = {
        'retrieval_backend': (
            'Azure OpenAI embeddings + Pinecone dense semantic retrieval'
            if backend == 'azure'
            else 'scikit-learn TF-IDF lexical retrieval'
        ),
        'retrieval_model': None,
        'embedding_dimensions': None,
        'pinecone_index': None,
        'pinecone_namespace': None,
        'generation_provider': None,
        'generation_model': None,
        'generation_prompt_version': GENERATION_PROMPT_VERSION if answers else None,
        'retrieval_top_k': TOP_K,
        'answer_evidence_top_k': TOP_K if answers else None,
    }
    if backend == 'azure':
        config.update({
            'retrieval_model': kavi.cloud.model,
            'embedding_dimensions': kavi.cloud.dim,
            'pinecone_index': kavi.cloud.name,
            'pinecone_namespace': kavi.cloud.namespace,
        })
    if answers:
        config['generation_provider'] = 'Azure OpenAI Responses API'
        config['generation_model'] = os.getenv('AZURE_OPENAI_CHAT_DEPLOYMENT', 'gpt-5-mini')
    return config


def redact_secrets(message):
    for name in ('AZURE_OPENAI_API_KEY', 'PINECONE_API_KEY'):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, '[REDACTED]')
    return message[:1000]


def valid_related_idea(idea, canonical):
    passage = canonical.get(idea.get('passage_id'))
    path = idea.get('path')
    if passage is None or not isinstance(path, list) or len(path) != 3:
        return False
    expected_types = ('TEACHES', 'RELATED_TO', 'TEACHES')
    if tuple(step.get('relationship') for step in path if isinstance(step, dict)) != expected_types:
        return False
    source_id = path[0].get('from')
    other_id = path[2].get('from')
    source = canonical.get(source_id)
    if source is None or other_id != passage.id or source.book == passage.book:
        return False
    if path[0].get('to') != path[1].get('from') or path[1].get('to') != path[2].get('to'):
        return False
    return (
        isinstance(idea.get('quote'), str)
        and normalize(idea['quote']) in normalize(passage.text)
    )


def row_key(row):
    return f"{row['id']}:{str(row['graph']).lower()}"


def failed_request_count(row):
    generation_failures = sum(
        'generation_error' in attempt
        for attempt in row.get('answer_debug', {}).get('answer_attempts', [])
    )
    return generation_failures or len(row.get('failed_requests', []))


def summarize(rows, answers):
    summary = {}
    for graph in (False, True):
        config_rows = [row for row in rows if row['graph'] is graph]
        in_scope = [row for row in config_rows if row['group'] in ('direct', 'life')]
        direct = [row for row in config_rows if row['group'] == 'direct']
        life = [row for row in config_rows if row['group'] == 'life']
        out = [row for row in config_rows if row['group'] == 'out']

        def hits(group_rows):
            return sum(bool(row.get('hit_at_5')) for row in group_rows)

        reciprocal_ranks = []
        for row in in_scope:
            ranks = row.get('expected_ranks', [])
            present = [rank for rank in ranks if rank is not None and rank <= TOP_K]
            reciprocal_ranks.append(1 / min(present) if present else 0)

        citation_proposals = [
            claim
            for row in config_rows
            for attempt in row.get('answer_debug', {}).get('answer_attempts', [])
            for claim in attempt.get('claims', [])
        ]
        exact = sum(
            claim.get('canonical_passage_exists')
            and claim.get('quotation_is_exact_source_span')
            for claim in citation_proposals
        )
        reviews = [
            review
            for row in config_rows
            for attempt in row.get('answer_debug', {}).get('answer_attempts', [])
            for review in attempt.get('claim_reviews', [])
        ]
        supported = sum(review['supported'] is True for review in reviews)
        answered = [
            row for row in config_rows
            if row.get('result') is not None and not row['result']['abstained']
        ]
        related_covered = sum(
            any(idea.get('valid_cross_book_path') for idea in row.get('related_idea_validation', []))
            for row in answered
        )
        infra_errors = sum(failed_request_count(row) for row in config_rows)
        entry = {
            'retrieval_hit_at_5': {'hits': hits(in_scope), 'total': 10, 'rate': hits(in_scope) / 10},
            'direct_hit_at_5': {'hits': hits(direct), 'total': 5, 'rate': hits(direct) / 5},
            'life_problem_hit_at_5': {'hits': hits(life), 'total': 5, 'rate': hits(life) / 5},
            'mrr_at_5': sum(reciprocal_ranks) / 10,
            'out_of_scope_correct_abstention': {
                'count': sum(
                    row.get('result') is not None and row['result']['abstained']
                    for row in out
                ),
                'total': 5,
            },
            'in_scope_false_abstention': {
                'count': sum(
                    row.get('result') is not None and row['result']['abstained']
                    for row in in_scope
                ),
                'total': 10,
            },
            'infrastructure_errors': infra_errors,
            'successful_answers_with_valid_cross_book_related_idea': {
                'count': related_covered,
                'total': len(answered),
            },
        }
        if answers:
            entry['citation_exactness'] = {
                'valid_original_quotations': exact,
                'generated_citations': len(citation_proposals),
                'rate': exact / len(citation_proposals) if citation_proposals else None,
            }
            entry['citation_semantic_faithfulness'] = {
                'method': 'LLM-judged by the configured Azure chat deployment; not human-reviewed',
                'supported_claim_citation_pairs': supported,
                'reviewed_claim_citation_pairs': len(reviews),
                'rate': supported / len(reviews) if reviews else None,
            }
        summary[str(graph).lower()] = entry
    return summary


def atomic_save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        'w', encoding='utf-8', dir=path.parent, prefix=f'.{path.name}.',
        suffix='.tmp', delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(document, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='azure', choices=['azure', 'tfidf'])
    parser.add_argument('--answers', action='store_true', help='Generate and validate answers for every question/configuration.')
    parser.add_argument('--output', type=Path, help='Output JSON; defaults to results-<backend>.json.')
    parser.add_argument('--resume', action='store_true', help='Resume incomplete rows from a matching output file.')
    args = parser.parse_args()

    output = args.output or ROOT / f'results-{args.backend}.json'
    output = output.resolve()
    protected = { (ROOT / 'results.json').resolve(), (ROOT / 'baseline-tfidf.json').resolve() }
    if output in protected:
        parser.error('Refusing to overwrite historical results.json or baseline-tfidf.json')
    if output.exists() and not args.resume:
        parser.error(f'{output} already exists; choose another --output or use --resume')

    passages = load()
    gold = freeze_gold(passages)
    canonical = {passage.id: passage for passage in passages}
    corpus_hash = corpus_fingerprint(passages)
    print(f'Validated and froze 15 questions (5 direct, 5 life, 5 out-of-scope); corpus sha256={corpus_hash}')
    try:
        kavi = Kavi(passages, args.backend)
    except Exception as exc:
        print(
            f'Evaluation initialization failed ({type(exc).__name__}): '
            f'{redact_secrets(str(exc))}',
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    config = model_configuration(kavi, args.backend, args.answers)
    run_identity = {
        'backend': args.backend,
        'answers': args.answers,
        'model_configuration': config,
        'corpus_sha256': corpus_hash,
        'gold': gold,
    }
    evaluation_key = hashlib.sha256(
        json.dumps(run_identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    rows_by_key = {}
    if args.resume and output.exists():
        existing = json.loads(output.read_text(encoding='utf-8'))
        if existing.get('run', {}).get('evaluation_key') != evaluation_key:
            parser.error('Cannot resume: backend, model configuration, corpus, or frozen gold differs')
        rows_by_key = {row_key(row): row for row in existing.get('rows', [])}

    document = {
        'run': {
            'started_at': datetime.now(timezone.utc).isoformat(),
            'backend': args.backend,
            'graph_configurations': [False, True],
            'answers_enabled': args.answers,
            'model_configuration': config,
            'corpus_sha256': corpus_hash,
            'evaluation_key': evaluation_key,
            'gold_frozen_before_retrieval': True,
            'questions': gold,
        },
        'summary': {},
        'rows': list(rows_by_key.values()),
    }

    total = len(gold) * 2
    for question in gold:
        for graph in (False, True):
            identity = f"{question['id']}:{str(graph).lower()}"
            previous = rows_by_key.get(identity)
            completed_count = sum(row.get('complete', False) for row in rows_by_key.values())
            if previous and previous.get('complete'):
                print(f"[{completed_count}/{total}] Resume: Q{question['id']} graph={graph}")
                continue
            print(f"[{min(completed_count+1,total)}/{total}] Q{question['id']} graph={graph}: {question['question']}", flush=True)
            row = {
                'id': question['id'],
                'group': question['group'],
                'question': question['question'],
                'expected': question['expected'],
                'expected_evidence': question['expected_evidence'],
                'graph': graph,
                'top_k': TOP_K,
                'complete': False,
                'error': None,
                'failed_requests': list(
                    (previous or {}).get(
                        'failed_requests',
                        [previous['error']] if previous and previous.get('error') else [],
                    )
                ),
            }
            try:
                ranked = kavi.retrieve(question['question'], graph=graph, k=TOP_K, debug=True)
                retrieval_debug = kavi.last_debug or {}
                final_ranks = retrieval_debug.get('final_ranks', [])
                top5_ids = [passage.id for passage in ranked]
                rank_lookup = {item['id']: item['rank'] for item in final_ranks}
                row.update({
                    'retrieved_passage_ids': top5_ids,
                    'retrieved_passages': [
                        {
                            'id': passage.id,
                            'book': passage.book,
                            'chapter': passage.chapter,
                            'section': passage.section,
                            'location': location(passage),
                            'rank': rank_lookup.get(passage.id),
                        }
                        for passage in ranked
                    ],
                    'expected_ranks': [rank_lookup.get(passage_id) for passage_id in question['expected']],
                    'hit_at_5': any(passage_id in top5_ids for passage_id in question['expected']) if question['expected'] else None,
                    'retrieval_debug': retrieval_debug,
                })
                if args.answers:
                    result = kavi.ask(
                        question['question'],
                        graph=graph,
                        debug=True,
                        top_k=TOP_K,
                    )
                    answer_debug = kavi.last_debug or {}
                    row['result'] = result
                    row['answer_debug'] = answer_debug
                    row['abstention_correct'] = (
                        result['abstained'] == (question['group'] == 'out')
                    )
                    validations = []
                    for idea in result['related_ideas']:
                        validations.append({
                            'idea': idea,
                            'valid_cross_book_path': valid_related_idea(idea, canonical),
                        })
                    row['related_idea_validation'] = validations
                    row['complete'] = True
                else:
                    row['complete'] = True
            except Exception as exc:
                row['error'] = {
                    'type': type(exc).__name__,
                    'message': redact_secrets(str(exc)),
                }
                row['failed_requests'].append(row['error'])
                if args.answers and kavi.last_debug:
                    row['answer_debug'] = kavi.last_debug
                row['complete'] = False
                print(
                    f"  ERROR {row['error']['type']}: {row['error']['message']}",
                    file=sys.stderr,
                    flush=True,
                )
            rows_by_key[identity] = row
            document['rows'] = list(rows_by_key.values())
            document['summary'] = summarize(document['rows'], args.answers)
            atomic_save(output, document)

    document['rows'] = sorted(document['rows'], key=lambda row: (row['id'], row['graph']))
    document['summary'] = summarize(document['rows'], args.answers)
    document['run']['finished_at'] = datetime.now(timezone.utc).isoformat()
    atomic_save(output, document)
    print(json.dumps(document['summary'], indent=2, ensure_ascii=False))
    print(f"Saved incremental results to {output}")


if __name__ == '__main__':
    main()
