# Architecture, migration, and research boundaries

## Flow

1. `preprocess.py` resolves topic constraints, retrieves labeled Wikidata triples, writes a graph/text/topic mapping, and optionally trains the released QuatE configuration.
2. `single_hop/generation.py` or `multi_hop/generation.py` builds the initial question pool using the original linguistic rules.
3. `inference.py` asks questions with bounded asynchronous workers, preserving order and both single/multi-hop result schemas.
4. The respective `iterator.py` scores responses and selects follow-up triples using relation statistics and nearby entity embeddings.

## Layout

| Module | Responsibility |
| --- | --- |
| `config.py`, `cli.py` | Typed settings, input validation, redacted dry runs, mode selection |
| `pipeline.py` | Shared lifecycle, seeding, lazy provider initialization, run isolation |
| `single_hop/pipeline.py`, `multi_hop/pipeline.py` | Mode-specific orchestration and iterator construction |
| `preprocess.py` | Shared Wikidata collection, graph/text artifacts, optional training/export |
| `retrieval.py` | Shared bounded, gradient-free entity similarity retrieval |
| `nlp.py` | Shared cached NLP resources; injectable for offline tests |
| `*/questiongenerator.py` | Released linguistic templates and filtering |
| `*/generation.py` | Initial question/path enumeration |
| `*/iterator.py` | Adaptive strategy and assessment |
| `inference.py` | Shared inference, checkpoint identity, completion journal, diversification |
| `llm/` | Provider configuration and synchronous/asynchronous compatible API wrapper |
| `algorithm/`, `algorithm_mh/`, `llm/` outside the package | Compatibility import shims |

The rule-heavy generators and adaptive algorithms remain recognizable rather than being replaced with new research methods. There is still scope to simplify their domain-specific traversal and relation statistics after establishing representative experiment fixtures.

## Concrete fixes

- CLI selects the correct pipeline and passes validated settings, rather than passing an argparse namespace into a filename argument. Boolean options can actually disable training and generation.
- The package installs correctly without modifying `sys.path`; configuration/help do not load NLP models or require provider credentials.
- Both modes share preprocessing and inference; shared NLP caching replaces duplicate resource initialization. Temperature and explicit batch size reach their intended components.
- MC generation removes the extra `self` argument and derives its correct option from the WH generator's answer. The historical reverse-query convention swaps endpoints at the caller; deriving the option from the generated answer avoids changing that contract. Single-hop object MC iteration now requests the object direction. Multi-hop noun/preposition templates are no longer rejected before their handling branch.
- Embedding retrieval bounds `top_k` by the entity population and loads stored models onto CPU before retrieval. Empty candidate sets stop iteration cleanly. Explicit question type controls scoring, even if a WH answer happens to be `A` or `Yes`. Fallback accounting is per input, so earlier inputs without candidates do not corrupt later decisions.
- Atomic checkpoint snapshots plus an append-only, fsynced completion journal replace full-file rewrites for every answer. Recovery validates input identities, including pending rows, before any API call. Journals ignore an incomplete final append after a crash. A single process owns each checkpoint path.
- Async workers do not block with `time.sleep`. Provider clients are closed between the separate event loops used by the released synchronous pipeline.
- Provider retries are bounded and limited to transport failures and transient status codes; authentication/validation errors propagate. SDK retries are disabled to avoid multiplying retry budgets. Refusal/filter errors are no longer silently turned into empty answers.
- Wikidata collection uses bounded requests with timeouts and escaped labels, fixes property identifier lookup, and selects truthy direct claims and retrieves English property labels through SPARQL rather than scraping one HTML page per property. Missing/empty data gives an explicit error.
- Neo4j export uses run-scoped `MERGE` statements and never deletes the database. Optional libraries load at their point of use.
- The text sampling helper leaves the full triple table intact, and training respects a custom text directory. Run-specific output folders prevent round/report overwrites across experiments.

## Scientific behavior and limitations

The paper describes the four-stage framework above. This is a refactor of the **released implementation**, not a claim of exact reproduction of every paper experiment.

- Single-hop WH scoring uses `all-MiniLM-L6-v2` cosine similarity with the released threshold of 0.6. The paper discusses additional comparison metrics; they are not invented or reproduced here. MC and yes/no retain their released exact-answer assessment.
- Single-hop adaptive selection retains the released percentile threshold, Laplace smoothing, and extra 5% exploration branch. Multi-hop retains its released nested-relation strategy. These are not silently substituted with a different selection algorithm.
- QuatE keeps the released 150-dimensional, 25-epoch, Adam/sLCWA/basic-negative-sampling configuration with seed 42. The sampled `testing` triples are drawn from the training facts: **those embedding metrics are not held-out generalization results**. Artifact training and QA assessment serve different purposes.
- The released multi-hop representation is a `networkx.DiGraph` over entity labels. Parallel relations between the same pair collapse to one label, and distinct Wikidata IDs with the same English label are not distinguished. Multi-hop traversal uses bounded shortest paths, not exhaustive path enumeration. Fixing these representation choices requires a separate methodological change and new experiment comparisons.
- English labels, sorting, corrected invalid MC questions, and corrected CLI dispatch can change generated question pools and scores relative to the original buggy release. No bit-for-bit or numerical equivalence is claimed.
- Python, NumPy and Torch are seeded, and set-derived entity ordering is stabilized. Live Wikidata changes, remote model behavior, dependency versions, hardware and pretrained resources can still affect results. Record the generated configuration and retain the exact artifacts used.
- Optional grammar filtering and GPT/translation diversification retain their released behavior, including fallback to a generated question in adaptive selection. They are not independent guarantees of factual or grammatical validity.
- Offline tests validate engineering behavior and small rule fixtures, including real single-hop and multi-hop adaptive rounds with fake LLM/NLP resources. Full QuatE training, pretrained NLP/semantic models, live model providers, translation, Neo4j and full paper evaluation have not been exercised by those tests.

## Endpoint references

- [OpenAI API reference](https://developers.openai.com/api/reference/overview)
- [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai)
- [HalluHunter paper](https://aclanthology.org/2026.findings-acl.1714.pdf)
