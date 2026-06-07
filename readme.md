# Identifying the Achilles' Heel: An Iterative Method for Dynamically Uncovering Factual Errors in Large Language Models

<p align="center" style="font-size: larger;">
  <a href="https://arxiv.org/abs/2401.00761">Identifying the Achilles' Heel: An Iterative Method for Dynamically Uncovering Factual Errors in Large Language Models</a>
</p>

<div>
  <p align="center" style="font-size: larger;">
    <strong>ACL 2026 Findings </strong>
  </p>
</div>



## What's New?

<p align="center">

![figure4](./assets/halluhunter.png)

</p>
Large Language Models (LLMs) like ChatGPT are foundational in various applications due to their extensive knowledge from pre-training and fine-tuning. Despite this, they are prone to generating factual and commonsense errors, raising concerns in critical areas like healthcare, journalism, and education to mislead users. Current methods for evaluating LLMs' veracity are limited by the need for extensive human labor, test data contamination, or limited scope, hindering efficient and effective exposure of errors. To address these challenges, we propose HalluHunter, a novel, fully automated framework for systematically uncovering factual inaccuracies in LLMs. HalluHunter employs a knowledge-graph-based approach, extracting fact triplets to generate diverse question types for single- and multi-hop reasoning using rule-based Natural Language Processing (NLP) techniques. Its iterative process starts with random triplet selection for question generation, followed by adaptive selection in subsequent iterations, targeting triplets where LLMs frequently err based on their performance analysis. Our extensive tests on nine prominent LLMs reveal that HalluHunter can trigger factual errors in up to 55% of tested questions. Moreover, we demonstrate that HalluHunter's test cases, particularly in adaptive selection, could further expose the weaknesses in benchmarking the factuality in LLMs meanwhile maintaining the coverage of questions. 



## HalluHunter

A lightweight framework to generate and iterate QA (question-answer) datasets from knowledge graph triples. It supports single-hop and multi-hop pipelines, LLM-based question filtering/diversification, embedding-backed retrieval, and optional Neo4j graph storage.

## End-to-End Flow (How HalluHunter Works)

HalluHunter follows an iterative pipeline from topic constraints to triplets, then to embeddings, then to generated QA sets and evaluation loops.

```
Topic constraints (data/*.json)
  -> Wikidata SPARQL triplet retrieval
  -> Graph + text artifact creation
  -> Embedding model training (PyKEEN)
  -> Question generation (WH / Yes-No / MC)
  -> LLM answering + scoring
  -> Iterative hard-case selection (next loop)
```

### 1) Define topic constraints in `data/*.json`

The `data` folder contains example topic-query constraints used to build Wikidata queries:

- `data/stem.json`
- `data/social_science.json`
- `data/humanity.json`

Each file is a JSON array of dictionaries. Each dictionary defines one topic filter using human-readable Wikidata relation/value labels. Example:

```json
[
  {"instance of": "scientific journal", "main subject": "computer science"},
  {"instance of": "human", "field of work": "mathematics"},
  {"instance of": "disease"}
]
```

You can edit these files directly to explore different domains. HalluHunter will convert the labels (for example `instance of`, `mathematics`) into Wikidata identifiers internally before querying.

Practical tips when editing:

- Use real Wikidata property/entity labels in English.
- You can put one or multiple relation-value pairs in the same object.
- Add more objects in the array to broaden coverage.

### 2) Collect fact triplets from Wikidata

During preprocessing, HalluHunter:

- Converts each label in your topic constraints to Wikidata IDs.
- Builds SPARQL query clauses from these constraints.
- Retrieves fact triplets in the form `(subject, relation, object)`.
- Cleans noisy rows and stores a subject-to-topic mapping.

This stage is implemented in `src/algorithm/preprocess.py` (`Preprocessor`).

### 3) Build graph/text artifacts

From retrieved triplets, the framework creates:

- A directed graph artifact (`graph/*.gpickle`).
- Triplet text files (`text/*_triplets.txt` and sampled `*_random_triplets.txt`).
- A topic mapping file (`text/*_topic_mapping.json`).

These files are then used by downstream embedding and question-generation stages.

### 4) Train an embedding model over triplets

If `--embedding_training` is enabled, HalluHunter trains a knowledge-graph embedding model (PyKEEN, QuatE) from the collected triplets.

Outputs include:

- Trained embedding model checkpoint.
- Entity ID map (used for nearest-neighbor retrieval).

These embeddings are later used to retrieve semantically related entities, especially for choosing distractors and selecting difficult triplets during iteration.

If you already have precomputed artifacts, you can skip this stage by setting `--embedding_training` to false and passing:

- `--text_path`
- `--topic_map_path`
- `--embedding_model_path`
- `--embedding_map_path`

### 5) Generate questions from triplets

Question generation uses rule-based NLP over `(subject, relation, object)` triplets to produce:

- WH questions
- Yes/No questions
- Multiple-choice questions

Optional steps include:

- Grammar checking (`--check_grammar`, requires `GINGER_IT_API_KEY`)
- Diversification/filtering with LLM or translation strategy

Generated question files are saved under `question/`.

### 6) Ask LLMs and iterate on hard cases

After an initial question batch is asked and scored, HalluHunter enters iterative loops:

- Analyze model performance on current questions.
- Use embeddings + exploration/exploitation strategy to select triplets likely to expose errors.
- Generate the next batch of targeted questions.
- Re-evaluate and continue for `--number_of_loops`.

Results and per-loop outputs are stored under `result/` (plus optional report JSON).

### 7) Single-hop vs multi-hop

- `--mode single-hop`: standard flow in `src/algorithm/main.py`.
- `--mode multi-hop`: extended exploration logic in `src/algorithm_mh/main.py`.

Both modes share the same high-level lifecycle: topic constraints -> triplets -> embeddings -> question generation -> iterative evaluation.

**Quick Start**
- **Python:** : Requires Python >=3.13.
- **Install:** Create a venv and install the package in editable mode:

```
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

**Configuration (LLM & APIs)**
- **LLM keys:** HalluHunter reads API keys from environment variables, `.env`, or an `apikey.json` in the repository root. Example environment variable names for OpenAI: `OPENAI_API_KEY` or `OPENAI_KEY`.
- **Alternative:** create `apikey.json` with providers, e.g. `{ "openai": "sk-..." }`.
- **Base URLs:** You can set provider base URLs via `OPENAI_BASE_URL`, etc., or rely on defaults defined in `src/llm/config.py`.
- **Ginger grammar API:** If you want grammar checking, set `GINGER_IT_API_KEY` in your environment.

**Running the pipeline (CLI)**
The primary entrypoint is `src/pipeline.py`. Example minimal runs:

Generate using default settings (single-hop):

```
python src/pipeline.py --mode single-hop --out_file_name stem --topics_path data/stem.json --question_generate_flag
```

Generate using OpenAI (example):

```
export OPENAI_API_KEY="sk-..."
python src/pipeline.py \
  --mode single-hop \
  --out_file_name stem \
  --topics_path data/stem.json \
  --question_generate_flag \
  --model gpt-4o \
  --provider openai \
  --temperature 0.7 \
  --number_of_loops 5
```

Key CLI flags:
- `--mode`: `single-hop` or `multi-hop`.
- `--out_file_name`: prefix for output files (timestamp appended).
- `--topics_path`: path to topics JSON (e.g., `data/stem.json`).
- `--question_generate_flag`: enable question generation stage.
- `--embedding_training`: train embeddings from retrieved triples. To skip training, provide `--text_path`, `--topic_map_path`, `--embedding_model_path`, and `--embedding_map_path`.
- `--model`, `--provider`, `--temperature`: LLM settings used by the question filtering/QA stages.
- `--hops`: for multi-hop runs, number of hops to explore.

Output directories (created automatically):
- `graph` — serialized graph files (gpickle) when building/visualizing graphs.
- `text` — preprocessed triples saved as text used for embedding training or waiving it.
- `question` — generated question files.
- `result` — question+answer pairs and related outputs.

**Programmatic usage**
You can use the pipeline classes directly. Example:

```py
from algorithm.main import HalluHunter

runner = HalluHunter(
    out_file_name="stem",
    topics_path="data/stem.json",
    graph_dir="graph",
    text_dir="text",
    neo4j_url=None,
    neo4j_username=None,
    neo4j_password=None,
    question_generate_flag=True,
    model="gpt-4o",
    provider="openai",
)

runner.run()
```

**Where to look in the code**
- `src/pipeline.py`: CLI wrapper and common arguments.
- `src/algorithm/main.py`: `HalluHunter` pipeline class (single-hop flow: preprocessor → question generator → iterator).
- `src/algorithm_mh/main.py`: multi-hop variant (multi-hop exploration logic).
- `src/llm/config.py` and `src/llm/llm.py`: LLM configuration and wrapper. See these for how the environment, `.env`, or `apikey.json` are used.
- `src/gingerit.py`: optional grammar-check helper (requires `GINGER_IT_API_KEY`).

**Notes & tips**
- The pipeline will automatically create directories indicated by flags if they do not exist.
- To skip embedding training and provide precomputed artifacts set `--embedding_training` to false and pass the respective `--text_path`, `--topic_map_path`, `--embedding_model_path`, and `--embedding_map_path`.
- Use `--check_grammar` to enable grammar checking of generated questions (requires `GINGER_IT_API_KEY`).
- For reproducible runs set `--seed`.

**Dependencies**
- See `pyproject.toml` for the full list; notable packages include `openai`, `sentence-transformers`, `spacy`, `networkx`, `neo4j`, and `pandas`.

**License & Contributing**
- This project contains a research-oriented pipeline. If you want help improving docs, adding CI, or packaging, open an issue or submit a PR.

Enjoy exploring and generating QA data with HalluHunter!

**License**

- This project is released under the Apache 2.0 License. See [LICENSE](LICENSE) for details.
