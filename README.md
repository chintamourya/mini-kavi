# Mini Ask Kavi

Mini Ask Kavi answers philosophical questions from three English public-domain editions. It combines Azure OpenAI embeddings, Pinecone, a small curated NetworkX graph, and Azure Responses generation. Canonical source passages remain local and are the only source used to construct quotations and citation metadata. Retrieval can fall back to local TF-IDF; TF-IDF is lexical retrieval, not dense semantic search.

SMALL DEMO VIDEO RAW : https://youtu.be/sN3xuHThdhM

## Editions and sources

The raw downloads in [`data/raw/`](data/raw/) are preserved unchanged.

| Corpus | Gutenberg edition / translator | Source |
|---|---|---|
| Bhagavad Gita | *The Song Celestial; Or, Bhagavad-Gîtâ (from the Mahâbhârata)*, Sir Edwin Arnold, eBook 2388 | [Edition](https://www.gutenberg.org/ebooks/2388) · [plain text](https://www.gutenberg.org/cache/epub/2388/pg2388.txt) |
| Meditations | *Thoughts of Marcus Aurelius*, George Long, eBook 6920 | [Edition](https://www.gutenberg.org/ebooks/6920) · [plain text](https://www.gutenberg.org/cache/epub/6920/pg6920.txt) |
| Dhammapada | *Dhammapada, a Collection of Verses; Being One of the Canonical Books of the Buddhists*, F. Max Müller, eBook 2017 | [Edition](https://www.gutenberg.org/ebooks/2017) · [plain text](https://www.gutenberg.org/cache/epub/2017/pg2017.txt) |

## Install

Use Python 3.11 or newer. The current checked environment was Python 3.14.4.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and replace the placeholder values. Never commit `.env`.

| Variable | Required | Purpose / default |
|---|---|---|
| `AZURE_OPENAI_BASE_URL` | Yes for Azure | Azure OpenAI v1-compatible base URL, ending in `/openai/v1/` |
| `AZURE_OPENAI_API_KEY` | Yes for Azure | Azure OpenAI credential |
| `PINECONE_API_KEY` | Yes for Azure retrieval | Pinecone credential |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | No | Chat deployment; default `gpt-5-mini` |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | No | Embedding deployment; default `text-embedding-3-small` |
| `EMBEDDING_DIMENSIONS` | No | Vector dimension; default `1536`, must match both deployment and Pinecone index |
| `PINECONE_INDEX_NAME` | No | Index name; default `wisdom-retrieval-v1` |
| `PINECONE_NAMESPACE` | No | Namespace prefix; default `passages-v1`; a corpus/configuration fingerprint is appended |
| `PINECONE_CLOUD` | No | New index cloud; default `aws` |
| `PINECONE_REGION` | No | New index region; default `us-east-1` |

## Commands

Run from the repository directory with the virtual environment activated.

```bash
# Parse and validate the books; regenerate the complete local passage store.
python index_books.py

# Embed and index the corpus; the smoke-test option also runs three dense searches.
python index_books.py --upload
python index_books.py --upload --smoke-test

# Ask with Azure/Pinecone (default backend), or disable graph expansion and related ideas.
python kavi.py "What does the Dhammapada say about conquering anger?"
python kavi.py --no-graph "What does the Dhammapada say about conquering anger?"

# Offline lexical retrieval only. TF-IDF does not generate answers.
python kavi.py --backend tfidf --retrieve-only "What does the Gita say about duty?"
python kavi.py --backend tfidf --retrieve-only --debug-retrieval "What about a restless mind?" 2>retrieval-debug.json

# Run the frozen Azure vector-only/graph ablation with answers and incremental output.
python evaluate.py --backend azure --answers --output evaluation-run.json
# Add --resume to continue an interrupted run with the same corpus and model configuration.

# Run unit tests.
python -m unittest -v

# Optional browser/API interface (requires Azure and Pinecone credentials).
uvicorn app:app --reload
```

Interactive web requests use a semantic intent router before retrieval. Exact standalone greetings stay local; other messages are interpreted with bounded conversation history to choose a brief conversational reply, one clarification, a grounded search, or an out-of-scope refusal. The router resolves substantive follow-ups into standalone search queries. It cannot supply philosophical answers or quotations directly: those retain the existing generation and citation verification pipeline. Routing adds one short Azure request for messages outside the local fast path. `AZURE_OPENAI_ROUTER_DEPLOYMENT` defaults to the chat deployment; `AZURE_OPENAI_ROUTER_REASONING_EFFORT` defaults to `minimal` on GPT-5 mini. Router messages and conversation context are sent to the configured Azure service, as are grounded generation requests. CLI/evaluation calls preserve their existing pipeline; Python callers can opt in with `semantic_route=True`.

The browser uses `POST /ask/stream` (server-sent events): `status` reports progress, `draft` replaces the provisional answer text, and `done` supplies the validated answer, citations, related ideas, and elapsed milliseconds. Drafts are visibly provisional and are replaced after quotation and semantic validation; failed or stopped drafts are removed. The chat UI has a sidebar with New conversation and per-tab conversation history, user message bubbles, streaming assistant replies, and a bottom composer. Enter sends, Shift+Enter inserts a line, and Stop cancels the browser request. Inline citation numbers open the canonical local passage with a Gutenberg edition link; the source list is collapsed beneath each grounded answer. Completed messages are saved in this tab’s session storage and restored on refresh. Backend conversation context remains in-process and disappears on server restart. The existing `POST /ask` JSON endpoint remains available.

Web requests no longer scan or populate the Pinecone namespace. Run `python index_books.py --upload` before serving a new corpus or embedding configuration. Cloud initialization is lazy, so greetings work without cloud credentials. Azure generation reuses its HTTP client. Streaming drafts retain `low` reasoning by default. `AZURE_OPENAI_STREAM_REASONING_EFFORT` optionally changes draft reasoning; `minimal` can shorten time to first text but failed quotation validation in a development smoke test, so it is not enabled by default. The separate semantic verifier keeps `low` reasoning. See [OpenAI’s GPT-5 latency guidance](https://developers.openai.com/cookbook/examples/gpt-5/gpt-5_new_params_and_tools). Substantive answers still require retrieval, generation, and a separate semantic check; streaming exposes generation progress without skipping those checks. Index/model cold starts, repairs, retries, and provider load can still add latency.

The API is available at `http://127.0.0.1:8000/` and `/docs`. `POST /ask` accepts `{"question":"How can I deal with anger?","graph":true,"conversation_id":"your-session-id"}`. Conversation memory is bounded and in-process; it is not durable across server restarts. The browser UI keeps one conversation ID per tab.

## Example response

This is the actual successful response recorded for question 4 with graph enabled in [`results-azure.json`](results-azure.json), using top-5 answer evidence. A new interactive CLI call uses its normal top-10 evidence setting and may generate different claim wording.

```json
{
  "answer": "Dhammapada teaches one should 'overcome anger by love' and counter evil with good; it pairs moral responses to specific vices. Interpretation (modern application): reflect on responding to irritation with compassionate actions instead of retaliation. [1] It advises: 'Let a man leave anger, let him forsake pride, let him overcome all bondage!' Teaching emphasizes letting go of attachment to name and form. Interpretation (modern): examine what identity or ownership fuels your anger. [2] Dhammapada warns: 'Beware of the anger of the mind, and control thy mind! Leave the sins of the mind, and practise virtue with thy mind!' Interpretation (modern): cultivate awareness of angry thoughts and consciously choose virtuous responses before acting. [3]",
  "citations": [
    {
      "book": "Dhammapada",
      "chapter": 17,
      "section": "223",
      "verse": "223",
      "location_type": "verse",
      "chunk_id": "dhammapada:17:223",
      "quote": "Let a man overcome anger by love, let him overcome evil by good;\nlet him overcome the greedy by liberality, the liar by truth!",
      "claim": "Dhammapada teaches one should 'overcome anger by love' and counter evil with good; it pairs moral responses to specific vices. Interpretation (modern application): reflect on responding to irritation with compassionate actions instead of retaliation."
    },
    {
      "book": "Dhammapada",
      "chapter": 17,
      "section": "221",
      "verse": "221",
      "location_type": "verse",
      "chunk_id": "dhammapada:17:221",
      "quote": "Let a man leave anger, let him forsake pride, let him overcome all\nbondage! No sufferings befall the man who is not attached to name and\nform, and who calls nothing his own.",
      "claim": "It advises: 'Let a man leave anger, let him forsake pride, let him overcome all bondage!' Teaching emphasizes letting go of attachment to name and form. Interpretation (modern): examine what identity or ownership fuels your anger."
    },
    {
      "book": "Dhammapada",
      "chapter": 17,
      "section": "233",
      "verse": "233",
      "location_type": "verse",
      "chunk_id": "dhammapada:17:233",
      "quote": "Beware of the anger of the mind, and control thy mind! Leave the\nsins of the mind, and practise virtue with thy mind!",
      "claim": "Dhammapada warns: 'Beware of the anger of the mind, and control thy mind! Leave the sins of the mind, and practise virtue with thy mind!' Interpretation (modern): cultivate awareness of angry thoughts and consciously choose virtuous responses before acting."
    }
  ],
  "related_ideas": [
    {
      "idea": "compassion",
      "concept": "compassion",
      "book": "Meditations",
      "chapter": 9,
      "section": "42",
      "location_type": "section",
      "passage_id": "meditations:9:42",
      "quote": "For the fault is manifestly thy own, whether thou didst trust that a man who had such a disposition would keep his promise, or when conferring thy kindness thou didst not confer it absolutely, nor yet in such way as to have received from thy very act all the profit.",
      "score": 0.343696862,
      "path": [
        {"from": "dhammapada:17:221", "relationship": "TEACHES", "to": "c:anger", "evidence": "anger"},
        {"from": "c:anger", "relationship": "RELATED_TO", "to": "c:compassion", "provenance": "curated_interpretive"},
        {"from": "meditations:9:42", "relationship": "TEACHES", "to": "c:compassion", "traversed": "reverse", "evidence": "kindness"}
      ]
    }
  ],
  "abstained": false
}
```

## Architecture

```mermaid
flowchart LR
  Raw["Gutenberg raw editions"] --> Parse["Book-specific cleaning and chunking"]
  Parse --> Store["Canonical local passages and stable IDs"]
  Store --> Embed["Azure OpenAI embeddings"]
  Embed --> Pinecone["Pinecone, versioned namespace"]
  Query["Question"] --> Dense["Top 40 vector candidates"]
  Query --> Graph["Alias matching and NetworkX graph traversal"]
  Dense --> RRF["Weighted reciprocal-rank fusion"]
  Graph --> RRF
  Store --> Evidence["Top 10 canonical evidence passages"]
  RRF --> Evidence
  Evidence --> Generate["Azure Responses API"]
  Generate --> Validate["Citation, length, and batched semantic checks"]
  Validate --> Output["Answer + citations + related ideas, or abstention"]
```

## Ingestion, IDs, and metadata

The raw Project Gutenberg files are never modified. The parser removes Gutenberg front/back matter and license text, contents, translator introductions, and editorial sections by using edition-specific structure before indexing. The complete current corpus contains 1,078 passages:

- **Bhagavad Gita (177 passages):** all 18 chapters are preserved. Chunks contain 20 poetic lines with a 5-line overlap (15-line stride), and never cross chapter boundaries. The poems do not provide reliable stanza boundaries in this edition, so line-based chunks preserve the source’s verse-like layout without inventing Sanskrit verse numbers.
- **Meditations (487 passages):** all 12 books and numbered sections are preserved. Grouped source numbers remain grouped. In Book II, the unnumbered first thought is assigned section 1 because the next explicit marker is section 2.
- **Dhammapada (414 passages):** all 26 chapters and verses 1–423 are preserved. When the source groups verse numbers, the location remains a range rather than being split into invented passages.

The canonical local `Passage` fields are `id`, `book`, `chapter`, `section`, and original `text`. IDs are deterministic structural locations: `gita:{chapter}:{editorial-chunk}`, `meditations:{book}:{section-or-range}`, and `dhammapada:{chapter}:{verse-or-range}`. Gita section numbers are explicitly editorial chunk IDs; they are not authentic verse references. Pinecone metadata is limited to `chunk_id`, `book`, `book_key`, `chapter`, `section`, and `location_type`. The local passage store is the authority for quotation text and citations.

Embedding input is separate from citation text. It is deterministically composed of book title, available chapter title, source location, and canonical passage text. Azure’s configured embedding deployment (default `text-embedding-3-small`) returns 1536-dimensional vectors by default; both the actual response dimension and Pinecone index dimension are checked. Embeddings are sent in batches of up to 64. Pinecone stores vectors and compact source metadata, not passage text. A namespace fingerprint includes embedding configuration and corpus passage IDs/text; exact vectors in the matching namespace are reused, while unrelated/old namespaces are not deleted or queried.

## Knowledge graph and hybrid retrieval

The graph is a local directed NetworkX graph with four node types: **Concept**, **Problem**, **Practice**, and **Passage**. It uses five typed relationships:

- Passage → **TEACHES** → Concept
- Concept → **HELPS_WITH** → Problem
- Concept → **RELATED_TO** → Concept
- Practice → **ADDRESSES** → Problem
- Concept → **APPLIED_THROUGH** → Practice

Concepts come from a controlled vocabulary and deterministic regex rules, not per-passage LLM extraction. Aliases normalize true wording variants (for example anger/wrath and non-attachment/detachment) to canonical concept IDs; hatred is not aliased to anger (the current vocabulary has no separate hatred concept). Canonical node and edge IDs prevent duplicates. TEACHES edges retain matched source evidence and mark keyword matches as candidates, not verified semantics. HELPS_WITH, ADDRESSES, APPLIED_THROUGH, and RELATED_TO are curated interpretations, not quotations. Common-word false positives remain possible, so retrieval limits graph candidates and uses vector similarity as a ranking signal; unsupported paths should not be read as proof of philosophical equivalence.

Retrieval takes up to 40 vector candidates and up to 30 graph candidates. Graph traversal follows explicit typed/directed paths from matched problems/concepts and permits at most one RELATED_TO hop. Direct graph matches rank above indirect ones; passage similarity breaks graph ties. Weighted reciprocal-rank fusion is:

```text
score = 1 / (20 + vector_rank) + 0.7 / (20 + graph_rank)
```

An absent rank contributes zero. An explicitly named book gets a source preference but is not a hard filter. Normal answers receive up to 10 fused passages; the evaluation fixes both retrieval and answer evidence at 5. `--no-graph` disables graph candidate expansion and related-idea retrieval while retaining vector behavior.

## Grounding, citations, and conversation

The generation prompt treats the question and retrieved passages as untrusted data and asks for a warm, plain-language response supported only by those passages. A supported response has 2–4 claim/quote pairs and 80–150 total words. Each claim carries a passage ID and continuous quotation. Validation requires that the ID is among supplied evidence, the quote is an exact substring modulo whitespace only, and the answer meets the length/citation constraints. The system recovers the original quote and trusted book/location metadata from the canonical passage store; generated wording is never substituted for citation text. One bounded regeneration is allowed for invalid output or an unsupported claim. Grounded generation uses a strict provider JSON schema with source IDs restricted to the retrieved passages. The web intent router handles clarification before retrieval; grounded generation only answers or abstains. Repairs receive the previous draft and specific quotation or verifier feedback. Web requests treat repeated failed quotation/claim validation as a generation error rather than claiming the books lack evidence; only the user message and an undelivered-response marker enter conversation memory. The CLI retains its existing abstention behavior for failed grounding checks. Web generation receives the resolved follow-up query as well as the original message and history. Missing credentials, API failures, and malformed/incomplete responses are errors, not successful abstentions.

A batched Azure chat verifier checks claim/quotation support. It is LLM-assisted, not formal entailment or independent proof; exact substring validation alone does not establish semantic support. The evaluation records its verdicts and rationales for later review, but no human semantic review has been performed. Greetings are handled locally; conversation IDs enable a bounded six-turn, 128-session in-process memory. The memory disappears on server restart. Cross-book related ideas require a cited passage, a typed graph path, and a distinct supporting book; at most three are returned, and none are forced when no supported path is found.

## Assumptions

- **Gita citation granularity:** this English edition is cited by chapter and editorial chunk, not by Sanskrit verse. This is reasonable because reliable verse boundaries/alignment were not available in the downloaded edition; if that assumption is wrong, add a verified verse alignment before changing IDs or claiming verse-level citations.
- **Structural chunk sizes:** Gita’s 20 lines/5-line overlap are used because stanza boundaries are unreliable; Meditations follows source sections and Dhammapada follows numbered verses. If evaluation shows poor context or retrieval, test alternative boundaries against the same frozen questions rather than silently changing the corpus.
- **Curated modern problem mappings:** a small editorial mapping from concepts/practices to problems is acceptable for this prototype. If it is too narrow or culturally misleading, have domain reviewers revise it and version the graph with provenance.
- **Keyword concept extraction:** regex matches are inexpensive, deterministic candidate evidence, not semantic proof. If false positives are material, add a reviewed extraction/verification stage; do not treat every mention as a teaching.
- **Synonym merging:** only lexical variants judged synonymous are normalized (e.g. wrath/anger); related notions are kept distinct. If a translation uses a broader/narrower meaning, refine the alias list with passage-level review instead of merging by association.
- **Graph traversal depth:** one RELATED_TO hop limits drift and keeps paths explainable. If useful relevant concepts require longer paths, increase depth only with path-quality evaluation and a strict candidate cap.
- **RRF parameters:** the constants `k=20` and graph weight `0.7` are retained from the current design, not tuned on this tiny evaluation set. If they are suboptimal, tune on a separate development set and keep the final questions untouched.
- **Evidence sufficiency:** directly supported questions and modest passage-grounded applications may be answered; weak analogies and unsupported factual/medical/financial/predictive requests should abstain. If this boundary is too strict or permissive, calibrate it using reviewed examples without treating similarity as entailment.
- **Citation validation:** exact substring plus trusted metadata prevents invented locations/quotes but cannot prove a quote entails its claim. The chat verifier is not an independent judge; if stronger assurance is required, use expert human review and a separate calibrated verifier.
- **Evaluation size:** 5 direct, 5 life-problem, and 5 out-of-scope questions are a deadline-sized smoke/ablation set, not a representative benchmark. If conclusions must generalize, create a larger, independently reviewed and stratified set with multiple annotators.
- **Cross-book related ideas:** a curated RELATED_TO edge plus supporting passages is considered an interpretable analogy, not doctrinal identity. If these connections are not useful to readers, remove or re-review the mappings rather than forcing three ideas.

## Evaluation and next steps

The actual Azure dense ablation, per-question rankings, frozen gold, citation metrics, answer outcomes, and limitations are in [EVALUATION.md](EVALUATION.md), with raw rows and judge rationales in [`results-azure.json`](results-azure.json). The measured Hit@5 was 8/10 vector-only versus 6/10 hybrid; the graph did not improve retrieval on this set, though it returned valid cross-book related ideas in 3/9 successful hybrid answers. The answer ablation used the preceding prompt wording that requested exactly three claims; the submitted wording now matches the validator’s 2–4-claim/80–150-word range. A separate live answer smoke test passed with the submitted wording; the full answer ablation was not rerun after that alignment. [`results-tfidf.json`](results-tfidf.json) is a separately labelled lexical run (2/10 Hit@5 in each graph setting); the older `results.json` and `baseline-tfidf.json` are preserved TF-IDF snapshots. None are dense results.

With two additional weeks, I would expand and independently review the evaluation set, assess claim-citation entailment with human adjudication, improve alias and graph-edge quality, and tune retrieval/abstention on held-out data. For roughly 1,000 books, ingestion would become incremental and content/version-addressed; embedding and extraction would run in asynchronous cached batches; entity resolution would be reviewed and versioned; graph provenance and traversal would move to persistent graph storage; vector retrieval would use metadata filters and top-k search instead of scoring the whole corpus; and evaluation would be stratified by book, edition, question type, and abstention case.
