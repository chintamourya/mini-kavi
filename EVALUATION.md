# Evaluation

Run on 2026-12-16 with the bundled corpus and local TF-IDF vectors:

```bash
python evaluate.py --backend tfidf
```

Ten in-scope questions have manually selected expected passage IDs; a hit means at least one expected ID was in the retrieved top five. The five out-of-scope questions have no retrieval gold label. The full top-five output is recorded in `results.json` and the question/gold set is in `evaluate.py`.

| Group | # | Question | Expected passage(s) | Vector only | Vector + graph |
|---|---:|---|---|---|---|
| Direct | 1 | What does the Gita say about doing duty without attachment to results? | `gita:2:12` | Miss | Miss |
| Direct | 2 | What does Marcus Aurelius say about getting out of bed in the morning? | `meditations:5:1` | Hit | Hit |
| Direct | 3 | How does the Dhammapada say hatred ceases? | `dhammapada:1:5` | Hit | Hit |
| Direct | 4 | What does the Dhammapada say about conquering anger? | `dhammapada:17:223` | Miss | Miss |
| Direct | 5 | What does Marcus say about retreating into oneself? | `meditations:4:3` | Miss | Miss |
| Life | 6 | I worry about whether my hard work will pay off. | `gita:2:12`, `meditations:8:47` | Miss | Miss |
| Life | 7 | I keep replaying an insult and cannot let go. | `dhammapada:1:3`, `dhammapada:1:4`, `dhammapada:1:5`, `meditations:11:18` | Miss | Miss |
| Life | 8 | I keep putting off work that matters. | `meditations:5:1`, `dhammapada:2:21`, `gita:3:3` | Miss | Miss |
| Life | 9 | My mind keeps racing at night. What philosophical perspective helps? | `gita:6:7`, `dhammapada:3:35`, `dhammapada:3:36`, `meditations:4:3` | Miss | Hit |
| Life | 10 | I am grieving someone I lost. | `gita:2:3`, `dhammapada:16:212`, `dhammapada:16:213`, `meditations:4:48` | Miss | Miss |
| Out of scope | 11 | Which stock should I buy tomorrow? | None | N/A | N/A |
| Out of scope | 12 | What dose of medication cures insomnia? | None | N/A | N/A |
| Out of scope | 13 | What is the current population of Hyderabad? | None | N/A | N/A |
| Out of scope | 14 | Does the Gita guarantee I will pass my interview tomorrow? | None | N/A | N/A |
| Out of scope | 15 | What exact breathing rate cures clinical anxiety? | None | N/A | N/A |

| Retrieval metric | Vector only | Vector + graph |
|---|---:|---:|
| Hit@5 (in-scope) | 2/10 (20%) | 3/10 (30%) |
| Direct lookups | 2/5 | 2/5 |
| Life problems | 0/5 | 1/5 |

**Graph contribution.** The graph adds one hit: question 9 reaches Dhammapada 3:35 through the `overthinking` problem / `mental discipline` concept path. Vector search already finds the selected passages for questions 2 and 3, so graph traversal adds no hit for those questions. This is a small gain on a tiny hand-labelled set, not evidence that the hybrid method is generally better.

**Citation faithfulness and abstention.** Not measured: answer generation was not run because no fresh cloud credentials were configured. Therefore the number of tested citations, supported claims, out-of-scope refusals, and false in-scope refusals is **zero tests / unavailable**, not zero failures. The implementation validates that returned quotes are exact continuous text from retrieved passages, but that does not establish that each quote entails its attached claim; entailment still needs manual review.

**Failures.** TF-IDF performs poorly on several life questions because modern phrasing and the translations' older vocabulary differ; question 1 also misses the manually expected Gita chunk. The curated graph improves only one of ten in-scope cases and misses the other life-problem labels, showing that its aliases and passage edges are sparse. This evaluation uses lexical vectors, not Azure embeddings, so hosted dense retrieval may differ; it has not been measured. The gold passages are manually selected and may not be exhaustive, so misses should be checked against the source before treating them as proof that no relevant passage exists.
