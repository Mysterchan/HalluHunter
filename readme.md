# HalluHunter

**Identifying the Achilles' Heel: An Iterative Method for Dynamically Uncovering Factual Errors in Large Language Models** — Findings of ACL 2026.

[Paper](https://aclanthology.org/2026.findings-acl.1714/) · [PDF](https://aclanthology.org/2026.findings-acl.1714.pdf) · [Architecture and research notes](docs/architecture.md)

![HalluHunter framework](assets/halluhunter.png)

HalluHunter probes language models for factual errors using Wikidata triples. It generates single-hop or multi-hop questions, assesses answers, and adaptively selects further questions using relation-level performance and embedding similarity.

This version reorganizes the original research code into an installable package, with shared inference and preprocessing, validated configuration, offline tests, and legacy import aliases. It retains the released question-generation rules and adaptive strategies, with the bug fixes and scientific limitations described in [the migration notes](docs/architecture.md). The original release remains available at commit `bffb4c8`.

## Install

Python 3.12 or later:

```bash
git clone https://github.com/Mysterchan/HalluHunter.git
cd HalluHunter
uv sync --extra research --extra dev
uv run python -m spacy download en_core_web_lg
```

Flair's `SequenceTagger.load("ner")` and WH scoring's `SentenceTransformer("all-MiniLM-L6-v2")` download pretrained models on their first use. Budget for those downloads before running experiments. spaCy's model must be installed explicitly; HalluHunter does not install packages during execution.

For configuration checks, inference utilities, or core development, `uv sync --extra dev` suffices. For pip, create a virtual environment and run `python -m pip install -e '.[research,dev]'` instead.

Optional extras:

- `research`: NLP models, PyTorch, pandas, PyKEEN, and semantic scoring.
- `neo4j`: optional graph visualization/export.
- `translation`: optional back-translation instead of GPT paraphrasing.
- `dev`: tests, lint, formatting, and build tools.

## Configure a provider

Copy `.env.example` to `.env` and set the API key for your chosen provider. Environment variables take precedence over `.env` and legacy `apikey.json`. OpenAI and Gemini default to their official endpoints. `OPENAI_BASE_URL`, `DEEPSEEK_BASE_URL`, `DASHSCOPE_BASE_URL`, and `GEMINI_BASE_URL` permit explicit compatible-endpoint overrides.

The wrapper uses the OpenAI-compatible Chat Completions protocol. Native Anthropic API calls are not supported. Model names must be valid for the provider you select.

## Run

Validate configuration without API calls, training, or model downloads:

```bash
uv run halluhunter \
  --out-file-name stem \
  --topics-path data/stem.json \
  --dry-run
```

Single-hop yes/no experiment:

```bash
uv run halluhunter \
  --out-file-name stem \
  --topics-path data/stem.json \
  --question-type yes_no \
  --number-of-questions-per-loop 20 \
  --number-of-loops 2 \
  --batch-size 5 \
  --model gpt-4o \
  --provider openai
```

This command retrieves Wikidata facts, trains a QuatE embedding model, generates and asks an initial set of 20 questions, then attempts **two additional adaptive rounds**. Live runs use external services and can incur model-provider charges. Start small to inspect question quality and coverage.

For multi-hop experiments, add `--mode multi-hop --hops 2` and use `--question-type yes_no` or `MC`. Single-hop also supports `wh`. Use `--diversify-method GPT` to enable optional LLM paraphrasing, or another nonempty value for back-translation with the `translation` extra. Use `--check-grammar-flag` for the optional Ginger API check.

To collect and train artifacts without generating questions, add `--no-question-generate-flag`. To reuse existing artifacts:

```bash
uv run halluhunter \
  --out-file-name reuse \
  --no-embedding-training \
  --text-path text/RUN_triplets.txt \
  --topic-map-path text/RUN_topic_mapping.json \
  --embedding-model-path embedding_model/RUN/trained_model.pkl \
  --embedding-map-path embedding_model/RUN/training_triples/entity_to_id.tsv \
  --question-type yes_no
```

A multi-hop run can also receive `--graph-path graph/RUN.gpickle`; otherwise it reconstructs the graph from the triples. Load pickle/torch artifacts only from a source you trust. Run `uv run halluhunter --help` for all options. Underscore aliases such as `--batch_size` are accepted; boolean flags use `--flag` / `--no-flag`, rather than a string `false`.

## Python API

```python
from halluhunter import HalluHunter, PipelineConfig

config = PipelineConfig(
    out_file_name="stem",
    topics_path="data/stem.json",
    question_type="yes_no",
    number_of_questions_per_loop=20,
    number_of_loops=2,
    batch_size=5,
    model="gpt-4o",
    provider="openai",
    temperature=0.0,
)
HalluHunter(config=config).run()
```

Use `HalluHunterMH` with `mode="multi-hop"` for multi-hop experiments. Keyword construction such as `HalluHunter(out_file_name="stem", topics_path="data/stem.json")` and the legacy imports `algorithm.main.HalluHunter` / `algorithm_mh.main.HalluHunterMH` remain supported after installation. Prefer the installed CLI or `python -m halluhunter`; `src/pipeline.py` is a compatibility entry point.

## Artifacts and recovery

Each run has a timestamp and random suffix. Question and result directories are isolated by run ID, preventing subsequent experiments from overwriting earlier rounds. The result directory contains a redacted configuration manifest and the default `report.json`.

- `text/RUN_triplets.txt`: tab-separated subject, relation, object labels.
- `text/RUN_topic_mapping.json`: subject label to topic.
- `graph/RUN.gpickle`: directed graph projection used for multi-hop traversal.
- `embedding_model/RUN/`: PyKEEN model and entity mapping.
- `question/RUN/`: generated question arrays and multi-hop candidate paths.
- `result/RUN/`: answers and per-round reports. **Answer files with a `.json` suffix are JSON Lines**, retained for compatibility; the report/config files are regular JSON.

`question_asking(...)` can resume an interrupted initial inference batch when called again with the **same question list and output path**. A sidecar input manifest binds every row to its input; a durable completion journal recovers completed requests after a process interruption. Successful batches compact back into ordered JSONL. Completed rows are skipped, failed rows remain pending, and mismatched inputs are rejected. Each checkpoint path must have one writer. A request completed by a provider just before a crash can still be billed again if its answer was not persisted.

The top-level CLI starts a new experiment each time; it does not automatically resume a complete adaptive experiment. Old checkpoints without input manifests must use a fresh output path.

## Development and validation

```bash
uv sync --extra dev
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
uv build
```

Core tests run without pretrained models, keys, or network access. Additional research fixtures run when NumPy, pandas and PyTorch are installed (included in `research`); they cover preprocessing, bounded embedding retrieval, and real single-hop/multi-hop adaptive rounds using a fake LLM and small injected NLP resources. CI runs both groups. These checks do **not** reproduce the paper's full experiments or validate live provider/Wikidata/Neo4j/model-download integrations.

## License

[Apache License 2.0](LICENSE).
