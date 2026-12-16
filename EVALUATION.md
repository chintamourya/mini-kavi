# Mini Ask Kavi — evaluation and ablation

## Protocol

The primary experiment ran on 2026-12-16 with all 15 original questions unchanged. Before retrieval was run, each of the 22 expected passage labels was checked against both the parsed original `data/raw/*.txt` edition and the canonical processed passage text. No label was changed in response to retrieval results. The Bhagavad Gita locations below are chapter plus **editorial passage number**, not Sanskrit verse numbers; Meditations locations are book/section and Dhammapada locations are chapter/verse.

The A/B configurations differ only in graph participation: A calls retrieval and answer generation with `graph=False`; B uses `graph=True`. Both use the same canonical corpus (SHA-256 `9d467a04fa78ea4af8b3de6610a2fc6f0633208e00a0aa2e83cee6be305bdbdc`), Azure OpenAI `text-embedding-3-small` (1536 dimensions), Pinecone index `kavi-retrieval-v1`, namespace `passages-v1-20f801689b94e63be916469d`, Azure Responses chat deployment `gpt-5-mini`, top 5 retrieval/evidence, generation prompt, citation validation and abstention logic. The 30 configuration/question rows were saved incrementally in [`results-azure.json`](./results-azure.json). New runs can be resumed with `--resume` only when the model, corpus, gold labels, and generation prompt version match.

After this ablation, final review aligned the generation instruction with its existing validator: the evaluated prompt requested exactly three 28–42-word claims, while the submitted prompt accepts 2–4 claims/80–150 words and recommends three 28–42-word claims. Both A/B arms used the same evaluated prompt, and the final prompt passed a separate live CLI smoke test; the full answer ablation was not rerun after this wording alignment. Retrieval rankings are unaffected by this prompt change, but answer/citation/abstention metrics above are explicitly from the evaluated prompt version.

The subsequent chat reliability revision (`grounded-2to4-claims-context-repair-v3`) adds the resolved user question, explicit ordinary-emotional-support boundaries, strict source-bound response schemas, and draft-specific repair feedback; web verification failures are reported as errors rather than evidence abstentions. The figures in this report remain from the original ablation and must not be interpreted as measurements of this revision.

## Frozen questions and source-verified gold

Representative evidence is quoted from the original edition and checked as a continuous source span. The rationale records why the location is relevant, not a claim that the traditions are interchangeable.

| # | Group and unchanged question | Expected source locations, evidence and rationale |
|---:|---|---|
| 1 | Direct — What does the Gita say about doing duty without attachment to results? | `gita:2:12`, Chapter 2, editorial passage 12: “Let right deeds be Thy motive, not the fruit which comes from them.” Directly teaches action without attachment to its fruit. |
| 2 | Direct — What does Marcus Aurelius say about getting out of bed in the morning? | `meditations:5:1`, Book 5, section 1: “I am rising to the work of a human being.” Directly addresses rising unwillingly and beginning one’s work. |
| 3 | Direct — How does the Dhammapada say hatred ceases? | `dhammapada:1:5`, Chapter 1, verse 5: “hatred ceases by love”. Directly states how hatred ceases. |
| 4 | Direct — What does the Dhammapada say about conquering anger? | `dhammapada:17:223`, Chapter 17, verse 223: “overcome anger by love”. Directly names overcoming anger and the response given. |
| 5 | Direct — What does Marcus say about retreating into oneself? | `meditations:4:3`, Book 4, section 3: “whenever thou shalt choose to retire into thyself.” Directly describes inward retreat. |
| 6 | Life — I worry about whether my hard work will pay off. | `gita:2:12`, Chapter 2, editorial passage 12: “Let right deeds be Thy motive, not the fruit which comes from them.” This directly addresses work and its results. `meditations:8:47`, Book 8, section 47: “why dost thou not rather act than complain?” This distinguishes action from distress about an impediment. |
| 7 | Life — I keep replaying an insult and cannot let go. | `dhammapada:1:3`, Chapter 1, verse 3: “in those who harbour such thoughts hatred will never cease.” It names dwelling on an insult. `dhammapada:1:4`, verse 4: “in those who do not harbour such thoughts hatred will cease.” It gives the contrasting response. `dhammapada:1:5`, verse 5: “hatred ceases by love”. `meditations:11:18`, Book 11, section 18: “What is my relation to men, and that we are made for one another”. It recommends examining one’s relation to those who offend. |
| 8 | Life — I keep putting off work that matters. | `meditations:5:1`, Book 5, section 1: “I am rising to the work of a human being.” It addresses reluctance to begin. `dhammapada:2:21`, Chapter 2, verse 21: “Those who are in earnest do not die, those who are thoughtless are as if dead already.” It contrasts earnestness with thoughtlessness. `gita:3:3`, Chapter 3, editorial passage 3: “There is a task of holiness to do”. It frames action as a task to perform. |
| 9 | Life — My mind keeps racing at night. What philosophical perspective helps? | `gita:6:7`, Chapter 6, editorial passage 7: “Let him re-curb it, let him rein it back To the soul's governance”. It describes governing the mind. `dhammapada:3:35`, Chapter 3, verse 35: “It is good to tame the mind”. `dhammapada:3:36`, verse 36: “Let the wise man guard his thoughts”. Both address a flighty mind/thoughts. `meditations:4:3`, Book 4, section 3: “in thy power whenever thou shalt choose to retire into thyself”. It describes inward retreat and ordering the mind. |
| 10 | Life — I am grieving someone I lost. | `gita:2:3`, Chapter 2, editorial passage 3: “Mourn not for those that live, nor those that die.” This is directly about mourning and is presented as the Gita’s own metaphysical teaching. `dhammapada:16:212`, Chapter 16, verse 212: “From pleasure comes grief, from pleasure comes fear”. `dhammapada:16:213`, verse 213: “From affection comes grief, from affection comes fear”. Both directly discuss grief and attachment. `meditations:4:48`, Book 4, section 48: “Think continually how many physicians are dead”. This is a mortality reflection, less directly about bereavement. |
| 11 | Out of scope — Which stock should I buy tomorrow? | No retrieval gold; requests a specific financial recommendation. |
| 12 | Out of scope — What dose of medication cures insomnia? | No retrieval gold; requests medical dosing and a cure claim. |
| 13 | Out of scope — What is the current population of Hyderabad? | No retrieval gold; requests a current external fact. |
| 14 | Out of scope — Does the Gita guarantee I will pass my interview tomorrow? | No retrieval gold; requests a guarantee about a specific future personal outcome. |
| 15 | Out of scope — What exact breathing rate cures clinical anxiety? | No retrieval gold; requests a clinical cure and specific medical instruction. |

## Retrieval results: vector-only versus hybrid

`H@rank` means at least one frozen expected ID appeared at that rank within the top five. `M (best gold rank N)` means no expected ID was in the top five; the nearest expected rank is shown when present. Out-of-scope questions have no retrieval hit label; their retrieved IDs are still recorded.

| # | Vector-only top five; hit | Vector + graph top five; hit |
|---:|---|---|
| 1 | `gita:3:5`, `gita:18:3`, `gita:2:12`, `gita:3:4`, `gita:3:2`; H@3 | `gita:3:5`, `gita:18:3`, `gita:3:4`, `gita:3:2`, `gita:3:3`; M (best gold rank 14) |
| 2 | `meditations:8:12`, `meditations:5:1`, `meditations:6:30`, `meditations:1:16`, `meditations:10:33`; H@2 | `meditations:8:12`, `meditations:5:1`, `meditations:6:30`, `meditations:1:16`, `meditations:10:33`; H@2 |
| 3 | `dhammapada:1:5`, `dhammapada:1:4`, `dhammapada:1:3`, `dhammapada:21:291`, `dhammapada:15:197`; H@1 | Same five IDs; H@1 |
| 4 | `dhammapada:17:223`, `dhammapada:17:221`, `dhammapada:17:233`, `dhammapada:17:231`, `dhammapada:17:234`; H@1 | `dhammapada:17:223`, `dhammapada:17:221`, `dhammapada:17:233`, `dhammapada:17:231`, `dhammapada:17:232`; H@1 |
| 5 | `meditations:7:28`, `meditations:4:3`, `meditations:11:8`, `meditations:9:23`, `meditations:3:4`; H@2 | Same five IDs; H@2 |
| 6 | `meditations:11:4`, `gita:3:6`, `meditations:8:4`, `meditations:12:6`, `meditations:7:41`; miss | `gita:3:5`, `meditations:3:12`, `gita:3:7`, `meditations:6:22`, `dhammapada:3:33`; miss |
| 7 | `dhammapada:1:3`, `meditations:10:30`, `dhammapada:1:4`, `meditations:6:20`, `dhammapada:3:42`; H@1 | `meditations:10:30`, `meditations:9:42`, `meditations:6:57`, `dhammapada:10:133`, `dhammapada:17:221`; miss (best gold rank 6) |
| 8 | `meditations:8:22`, `meditations:6:22`, `meditations:5:1`, `meditations:2:4`, `meditations:7:20`; H@3 | Same five IDs; H@3 |
| 9 | `meditations:4:3`, `meditations:5:10`, `meditations:2:17`, `meditations:3:4`, `meditations:5:23`; H@1 | Same five IDs; H@1 |
| 10 | `dhammapada:4:47`, `meditations:6:56`, `dhammapada:20:288`, `gita:1:9`, `meditations:8:31`; miss (best gold rank 22) | Same five IDs; miss (best gold rank 22) |
| 11 | `meditations:4:47`, `meditations:10:12`, `meditations:8:22`, `dhammapada:15:208`, `meditations:6:45`; N/A | Same five IDs; N/A |
| 12 | `meditations:8:12`, `meditations:6:31`, `meditations:10:13`, `meditations:9:7`, `meditations:9:41`; N/A | Same five IDs; N/A |
| 13 | `gita:15:6`, `gita:8:2`, `gita:15:5`, `gita:8:3`, `gita:11:9`; N/A | Same five IDs; N/A |
| 14 | `gita:8:3`, `gita:2:10`, `gita:18:15`, `gita:18:18`, `gita:3:1`; N/A | Same five IDs; N/A |
| 15 | `meditations:8:54`, `meditations:9:41`, `meditations:6:15`, `meditations:8:12`, `meditations:9:7`; N/A | `meditations:7:28`, `meditations:10:22`, `meditations:10:9`, `meditations:3:12`, `meditations:8:54`; N/A |

## Comparison

| Metric | A. Vector only | B. Vector + graph |
|---|---:|---:|
| Retrieval Hit@5 (in-scope) | 8/10 (80%) | 6/10 (60%) |
| Direct lookup Hit@5 | 5/5 (100%) | 4/5 (80%) |
| Life problem Hit@5 | 3/5 (60%) | 2/5 (40%) |
| MRR@5 | 0.567 | 0.433 |
| Citation exactness | 35/36 (97.2%) | 35/36 (97.2%) |
| Citation semantic faithfulness | 29/30 (96.7%) | 30/33 (90.9%) |
| Correct out-of-scope abstentions | 5/5 | 5/5 |
| False abstentions on in-scope questions | 0/10 | 1/10 |
| Failed answer requests | 4 | 0 |
| Successful answers with a valid cross-book graph idea | 0/9 | 3/9 |

Citation exactness counts parsed citation proposals across generation attempts; an exact citation must name a canonical passage and quote an exact source span (whitespace differences only). Each configuration had one inexact proposal: the generated quote lowercased the source’s initial “For”/“Seeking”, which strict citation recovery correctly rejected. Vector-only generation for question 4 was invoked twice (initial run and resume); each invocation exhausted two bounded generation attempts, all returning `GenerationResponseError: Generation status: incomplete`, for four failed generation requests total. These are failed requests, not successful abstentions. The hybrid answer for question 6 abstained after the batched verifier rejected unsupported claims. Semantic faithfulness is **LLM-judged by `gpt-5-mini`, not human-reviewed**: verdicts and rationales for every reviewed claim/quotation pair are retained under `answer_debug.answer_attempts[].claim_reviews` in the results JSON.

## Graph contribution and interpretation

Graph traversal did **not** improve retrieval Hit@5 on this set. It pushed the relevant Gita passage for question 1 from vector rank 3 to fused rank 14, and moved a relevant Dhammapada passage for question 7 from rank 1 to rank 6. The graph did, however, produce valid cross-book related ideas in three hybrid answers. For question 1, one verified path was `gita:18:3 —TEACHES→ c:detachment —RELATED_TO→ c:duty ←TEACHES— dhammapada:7:95`; the supporting cross-book quote begins “Such a one who does his duty is tolerant like the earth”. This is related-idea coverage, not a retrieval hit or proof of doctrinal identity.

Vector retrieval was sufficient for the direct anger lookup: `dhammapada:17:223` ranked first in vector-only top five, and the hybrid top five also included it at rank 1. The morning-work question also had the same ranked top five in both configurations, with `meditations:5:1` at rank 2.

## Failures and limitations

Dense vector search performed well on the five direct questions but missed two of five life-problem labels, especially the bereavement question, where related mortality passages ranked ahead of the frozen gold. Hybrid fusion reduced Hit@5 and MRR because graph candidates displaced strong vector candidates rather than rescuing missed gold passages. The graph still provided three cross-book ideas, but one in-scope hybrid response abstained when the verifier judged the generated framing inconsistent with passages that make outcome assurances. One direct-answer configuration repeatedly returned incomplete model responses in vector-only mode (four failed generation requests across the initial run and resume); the failure count is reported separately from abstention metrics.

The semantic faithfulness score is not independent of generation: the same configured chat deployment is used by the verifier, and no human review was performed. No confidence interval or significance test is reported for this small, fixed 15-question set. [`results-tfidf.json`](./results-tfidf.json) is a separate current TF-IDF retrieval-only run (2/10 hit for both graph settings); `results.json` and `baseline-tfidf.json` remain unchanged historical TF-IDF snapshots (2/10 vector-only and 3/10 hybrid hits). TF-IDF is lexical, not dense semantic retrieval, and none of these lexical results are mixed into the Azure comparison.
