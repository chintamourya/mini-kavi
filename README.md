# Wisdom Engine — Mini Ask Kavi take-home

A small, evidence-constrained philosophical QA system over three supplied Project Gutenberg editions. This is a working local retrieval prototype with Azure/Pinecone adapters that still require live verification.

## Setup and run

Python 3.11 or 3.12 is recommended. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

For hosted answers and dense retrieval, put **newly issued** Azure OpenAI and Pinecone credentials in `.env`; do not commit it. The first Azure-backed run creates a cosine index (1536 dimensions, default serverless AWS `us-east-1`), embeds the corpus and writes to a fingerprinted namespace. Override the index region/name in `.env` if needed. The supplied texts are already in `data/raw/`; ingestion does not depend on their original `pgNNNN.txt` filenames. No graph service is required.

```bash
python index_books.py                 # local preview; no cloud requests
python index_books.py --upload        # embed and upsert to Pinecone
uvicorn app:app --reload              # open http://127.0.0.1:8000/
python kavi.py "I feel anxious about my career"
python kavi.py --no-graph "I feel anxious about my career"
python evaluate.py --backend azure --answers
python -m unittest -v
```

The browser UI is served at http://127.0.0.1:8000/. The API docs are at http://127.0.0.1:8000/docs; POST `/ask` with `{"question":"How can I deal with anger?","graph":true}`.

Without cloud credentials, verify local retrieval and run the retrieval ablation:

```bash
python kavi.py --backend tfidf --retrieve-only "What does the Gita say about duty?"
python evaluate.py --backend tfidf
```

TF-IDF is the offline lexical-vector fallback; it does not generate answers. Answer generation and the Azure/Pinecone evaluation require working cloud credentials.

## Design

```
Gutenberg files -> structural parsing -> stable passage IDs
                -> Azure embeddings -> Pinecone cosine retrieval
                -> curated concepts/problems/practices -> NetworkX graph
Question -> vector search + problem/concept alias matching -> bounded graph traversal
         -> weighted reciprocal rank fusion -> top 10 evidence passages
         -> Azure Responses API -> claim-level JSON -> exact quote/length validation
         -> answer + citations + cross-book graph paths OR abstention
```

**Ingestion.** Project Gutenberg 2388 (Edwin Arnold, The Song Celestial), 6920 (George Long, Thoughts of Marcus Aurelius), 2017 (F. Max Müller, Dhammapada). Original files are retained unchanged, including their license. Indexing excludes headers, footers, prefaces and the Meditations philosophical supplement. Gita is segmented by chapter and overlapping groups of 20 poetic lines with stride 15, with editorial passage numbers (not fabricated Sanskrit verse numbers). Meditations preserves book and section. Dhammapada preserves verse numbers and combined verse ranges; coverage assertion verifies all 423 verse numbers. 1,084 passages were parsed. Stable IDs are edition-specific. Whitespace at line boundaries is normalized for quote matching, then the source wording is restored. Footnote markers inside main text are retained rather than silently changing quotations.

**Vectorization plan.** Use the structural parser as the single source of truth: clean Gutenberg wrappers first, keep Meditations sections and Dhammapada verses intact, and use short overlapping line groups only for the Gita where the edition has no verse numbering. Embed each chunk's original cleaned text (not summaries or graph labels) with the configured Azure embedding deployment. Upsert under its stable passage ID; attach `chunk_id`, canonical book name/key, translator, Gutenberg edition ID, chapter, section/verse, and location type as filterable metadata. Keep quote text in the local corpus so citations can be validated against source text. `index_books.py` previews this exact parsed corpus without contacting providers; `--upload` performs embedding and Pinecone upserts, then checks the namespace vector count. It costs embedding usage on the first upload; matching corpus/model/dimension fingerprints are reused on later runs.

**Graph.** Four node types (Concept, Problem, Practice, Passage) and four required edge types. The prototype deliberately uses a small curated rule vocabulary rather than paid LLM extraction: 12 canonical concepts, regex synonym aliases, explicit philosophical problem/practice mappings and related concept pairs. Canonical IDs and a directed NetworkX graph prevent duplicate nodes/edges. Passage edges require a matching source phrase, stored as evidence. This reduces unsupported edges but does not prove that the passage teaches the concept: keyword mentions can be false positives. Curated conceptual relationships are interpretive, not proof of doctrinal equivalence. There is no automated semantic weak-edge review yet. JSON graph is persisted to `data/processed/wisdom_graph.json` for inspection. NetworkX is inexpensive, deterministic and easy to explain; no separate graph database is justified at this scale. Practices are represented but do not independently drive retrieval in this version.

**Retrieval.** Azure text-embedding-3-small, 1536 dimensions; Pinecone returns cosine scores for the small corpus. Vector rank and graph rank are fused with `1/(20+rank)` and `0.7/(20+rank)` respectively. Graph traversal matches a problem or concept alias, follows incoming HELPS_WITH edges and one RELATED_TO hop, then finds incoming TEACHES edges. Direct paths rank above related paths; cosine breaks graph-score ties. Explicit book names boost rather than hard-filter results, allowing cross-book connections. No graph mode removes graph rank and related ideas. Evaluation uses the same queries and retrieval settings for both. The offline TF-IDF path is a diagnostic fallback, not equivalent to dense embeddings.

**Grounding.** The Responses API uses gpt-5-mini and receives only retrieved passages. The prompt requires 2–4 claim/quote pairs, 80–150 words, no external knowledge, and refusal if the evidence is inadequate. The validator checks passage membership, continuous exact source quotes (modulo whitespace), length and citation count, and restores original quoted text. Related ideas are selected via graph paths from cited concepts to a passage in a different book among retrieved candidates. Exact quote matching is not semantic entailment; manual faithfulness review remains necessary. The current abstention relies on model judgment and structural validation rather than calibrated retrieval thresholds. Operational API errors are not counted as abstentions.

## Assumptions

- English Arnold's edition is authoritative for citations; use editorial passage numbers if verse mapping is absent. If canonical verses are required, obtain a verified alignment rather than guess.
- A small curated ontology is acceptable; if comprehensive coverage is needed, extract candidate concepts with an LLM and validate them with source spans and editorial review before adding edges.
- A philosophical response to a modern problem is acceptable if the cited teachings support the interpretation; specific medical, financial or predictive claims are not covered. If a stricter scope is required, use a calibrated scope classifier.
- Two to four supporting claim/quote pairs are sufficient for this prototype. If a single explicit passage is enough, adjust the citation policy.
- Cross-book analogy is not doctrinal identity. Related ideas are limited to available graph paths; sometimes none will be found, which is an acknowledged gap against the requested 1–3.
- The Azure deployment supports the OpenAI-compatible v1 Responses and embeddings endpoints; this is not yet verified live. If unavailable, adapt the adapter to the resource's supported API.
- Pinecone's chosen region is available for the account; if not, change the environment configuration. A new index is created only if absent; an incompatible existing index fails rather than being deleted.

## Evaluation and limitations

See `EVALUATION.md`, `evaluate.py` and `results.json` for the reproduced offline results (`baseline-tfidf.json` is the supplied starter snapshot with the same rows). Azure dense retrieval, generation, abstention and semantic faithfulness remain unmeasured. Do not present the offline numbers as cloud results. Optional multilingual support and visualization are not implemented. The graph is curated rather than LLM-extracted. This is a working retrieval prototype, not a fully evaluated answer system.

## Next two weeks / 1,000 books

Freeze an independently reviewed evaluation set, run dense ablation, improve semantic concept matching, add source-backed LLM extraction with cached batches and human review, calibrate abstention and add claim entailment checking. At 1,000 books use incremental ingestion, versioned embeddings and namespaces, metadata-filtered top-k search instead of querying the entire corpus, a persistent graph store with provenance and indexed traversal, async workers, caching, observability and stratified regression tests. Preserve editions and exact citation spans across updates.
