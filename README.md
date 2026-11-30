# TechRAG

**Agentic retrieval-augmented generation for enterprise search.** Instead of retrieving once, a
reasoning LLM directs its own research: it decides what to search for, which documents to read and
when it has enough evidence to answer.

On 500 questions from [EnterpriseRAG-Bench](#evaluation), the agent
**scored 41% higher than single-shot RAG** (0.745 vs. 0.529; 95% bootstrap CI for the +0.215 gain:
+0.176 to +0.256) with the same model and index, at about 1.6 times the time per question. The
reported results use an off-the-shelf `qwen3.5:9b`. Scores come from an LLM judge on a
2,723-document subset of the roughly 512k-document corpus ([full results](#results)).

- **Framework-free agent:** the model is given two tools, `search` to find relevant passages and
  `read_doc` to read a full document page by page. It calls them in a
  bounded loop with step, context and duplicate-call limits, and is prompted
  to flag conflicting documents and to say when evidence is missing.
- **Head-to-head evaluation:** the agent and a single-shot baseline answer the same questions, and
  an LLM judge scores each answer against a checklist of expected facts. A self-test checks the
  judge on answers whose scores are already known. Results are broken down by question type.
- **Traceable experiments:** each baseline and agent run saves a validated run manifest of its
  settings, code commit and data versions. MLflow logs scores, results and agent traces so runs can
  be compared in a browser, and DVC versions the data subsets and search indexes in S3, linking each
  result to the data behind it.
- **Containerized deployment:** an app for the agent built with FastAPI, React and nginx, run with
  Docker Compose and smoke-tested in GitHub Actions CI.

**Tech stack:** Python · FastAPI · React · TypeScript · Docker · CI/CD with GitHub Actions · MLflow · DVC · AWS

## Workflow

The agent works in a loop of thought, action and observation. It weighs what it knows and what is
still missing, then calls `search` to locate evidence across the corpus or `read_doc` to read one
document in depth. Each result is added to its context, and the cycle repeats until the evidence is
sufficient for a final answer or a step or context limit forces one.

![Reasoning agent workflow: the user's query goes to a thought step, which picks an action: search (a shallow scan of the corpus with many hits) or read_doc (a deep read of one document). The new evidence is re-evaluated in another thought step until it is sufficient for a final answer.](docs/workflow.png)

## Results

On all 500 questions over a 2,723-document subset (723 gold documents plus 2,000 distractors), the reasoning agent scored **0.745** against the baseline's **0.529**:
+0.215, 95% bootstrap CI +0.176 to +0.256. It costs about 1.6 times as much time per question
(23.4 s and 3.5 model turns on average, against 15.0 s and a single model call), and about
10,800 tokens. 

| Question type | n | Baseline | Agent | Δ |
| --- | ---: | ---: | ---: | ---: |
| constrained | 30 | 0.354 | 0.683 | +0.330 |
| project_related | 40 | 0.262 | 0.586 | +0.324 |
| intra_document_reasoning | 40 | 0.687 | 0.925 | +0.238 |
| completeness | 20 | 0.342 | 0.572 | +0.230 |
| semantic | 125 | 0.375 | 0.598 | +0.223 |
| basic | 175 | 0.628 | 0.848 | +0.220 |
| conflicting_info | 20 | 0.613 | 0.736 | +0.123 |
| miscellaneous | 20 | 0.796 | 0.898 | +0.102 |
| info_not_found | 20 | 1.000 | 1.000 | 0 |
| high_level | 10 | 0.432 | 0.408 | −0.023 |
| **All** | **500** | **0.529** | **0.745** | **+0.215** |


To reproduce:

```sh
uv run techrag-subset --out-dir data/subsets/dev_2000 --distractors 2000
uv run techrag-ingest data/subsets/dev_2000 --index-dir .index/dev_2000
uv run techrag-baseline --subset data/subsets/dev_2000 --index-dir .index/dev_2000 --output eval/baseline2k_q500.jsonl
uv run techrag-agent --subset data/subsets/dev_2000 --index-dir .index/dev_2000 --output eval/agent2k_q500.jsonl
uv run techrag-compare eval/baseline2k_q500.jsonl eval/agent2k_q500.jsonl
```

## Setup

What you need depends on what you run:

| Requirement | Needed for |
| --- | --- |
| uv and Python 3.12+ (uv can download Python for you) | Everything run with `uv run` |
| Ollama, installed and running | Asking questions, the judge, the baseline and the agent |
| Docker with Compose | The containerized app; Compose starts its own Ollama |
| AWS credentials | Pulling or pushing data with DVC |

Install the dependencies, the `techrag-*` commands and the dev tools (pytest, ruff):

```sh
uv sync
```

Download EnterpriseRAG-Bench (about 1.4 GB), the documents and questions for the evaluation:

```sh
uv run hf download onyx-dot-app/EnterpriseRAG-Bench --repo-type dataset \
  --local-dir data/external/EnterpriseRAG-Bench
```

Pull the model that answers, researches and judges (needs Ollama installed and running):

```sh
ollama pull qwen3.5:9b
```

## Evaluation

The 500 questions of EnterpriseRAG-Bench come in ten types, from direct lookups to questions that
need many documents or have no answer in the corpus; see
[docs/enterprise-rag-bench.md](docs/enterprise-rag-bench.md). An LLM judge scores each answer
against the question's checklist of facts: the share of facts stated (completeness), or 0 if the
answer contradicts the reference or makes a forbidden claim.

Build the default dev subset (every gold document plus 20,000 random distractors) and index it:

```sh
uv run techrag-subset                    # data/external/EnterpriseRAG-Bench -> data/subsets/dev
uv run techrag-ingest data/subsets/dev   # data/subsets/dev -> .index/dev
```

Test the judge on answers with known scores:

```sh
uv run techrag-judge
```

Run the agent and single-shot RAG on all 500 questions:

```sh
uv run techrag-agent
uv run techrag-baseline
```

Each answer is saved as soon as it is graded, so rerunning a command resumes an interrupted run;
pass `--fresh` to start over.

Compare the two results:

```sh
uv run techrag-compare eval/baseline.jsonl eval/agent.jsonl
```

Run any command with `--help` for its options.

## Experiment tracking

Each baseline and agent run saves a manifest of its settings, git commit and data versions next to
its results. These runs and judge self-tests are also logged to MLflow. To browse them, from the directory you ran the commands in:

```sh
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```

DVC versions the data subsets and indexes in S3, with the pipeline defined in
[dvc.yaml](dvc.yaml) and its settings in [params.yaml](params.yaml):

```sh
uv run --group data dvc pull       # fetch from S3 the versions listed in dvc.lock
uv run --group data dvc repro      # rerun stages whose code, params or data changed
uv run --group data dvc push       # upload the rebuilt data to S3
uv run --group data dvc checkout   # if data doesn't match dvc.lock, update it from the local cache
```

To see where things stand (none of these change any data):

```sh
uv run --group data dvc status       # check whether local code, params and data match dvc.lock
uv run --group data dvc status -c    # differences between the local cache and S3
uv run --group data dvc diff         # data added, modified or deleted since the last git commit
uv run --group data dvc params diff  # settings in params.yaml changed since the last git commit
uv run --group data dvc dag          # the pipeline's stages and how they depend on each other
```

## Core RAG toolkit

The retrieval pieces the experiment above builds on, usable on their own over any Markdown docs
(the examples below use the dev subset built above).

### 1. Build the index

```sh
uv run techrag-ingest [data_dir]
```

Reads every `*.md` file under `data_dir` (default `data/subsets/dev`), chunks it, embeds the chunks, and
writes the index to `.index/dev/` (git-ignored). The embedding model is downloaded on first use.

| Option | Default | Description |
| --- | --- | --- |
| `--index-dir` | `.index/dev` | Where to write the index |
| `--size` | `500` | Max characters per chunk |
| `--overlap` | `50` | Characters shared by adjacent chunks |
| `--model` | `BAAI/bge-small-en-v1.5` | sentence-transformers model |

### 2. Search

```sh
uv run techrag-retrieve "What is our parental leave policy?" -k 3
```

Prints the `k` most similar chunks (default 5) with their source file and cosine similarity.
`--index-dir` and `--model` must match what was used for ingest. `--mode bm25` ranks by keyword
match (BM25) instead of embedding similarity and prints the BM25 score; chunks sharing no term
with the query are not returned. `--mode hybrid` merges the dense and BM25 rankings with
reciprocal rank fusion and prints the fused score (`sum of 1/(60 + rank)`, so it is only
comparable within one query).

### 3. Ask

```sh
ollama pull llama3.2:3b   # once
uv run techrag-ask "What is our parental leave policy?"
```

Retrieves the top `k` chunks for the question, sends them to a local Ollama model, and prints
the answer followed by the numbered sources. The model is instructed to answer only from the
provided passages and cite them like `[1]` or `[2][3]`; the numbers match the source list. If
the passages don't contain the answer it should say so instead of guessing.

```
Parental leave is ... [1]

Sources:
[1] hr/doc_123.md  (score 0.812)
[2] hr/doc_456.md  (score 0.640)
```

Requires an Ollama server running at `http://localhost:11434`. Errors such as an unreachable
server, a model that hasn't been pulled, or a missing index exit with an `error: ...` message.

| Option | Default | Description |
| --- | --- | --- |
| `-k` | `5` | Number of chunks given to the model |
| `--llm` | `llama3.2:3b` | Ollama model to answer with |
| `--ollama-url` | `http://localhost:11434` | Ollama server address |
| `--index-dir` | `.index/dev` | Index to search |
| `--embedding-model` | `BAAI/bge-small-en-v1.5` | Must match the ingest model |
| `--mode` | `dense` | Retrieval method: `dense` (embeddings), `bm25` (keyword match) or `hybrid` (both, fused) |

### 4. Serve

```sh
uv run techrag-serve
```

Starts an HTTP API on `http://127.0.0.1:8000`. The index is read and the embedding model is
loaded once at startup (so it can take a few seconds to come up), not per request. A missing
or inconsistent index exits with an `error: ...` message. Interactive docs are at `/docs`.

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Address to listen on |
| `--port` | `8000` | Port to listen on |
| `--index-dir` | `.index/dev` | Index to serve |
| `--embedding-model` | `BAAI/bge-small-en-v1.5` | Must match the ingest model |
| `--llm` | `llama3.2:3b` | Ollama model used by `/ask` |
| `--ollama-url` | `http://localhost:11434` | Ollama server address |

| Endpoint | Description |
| --- | --- |
| `GET /healthz` | Returns `{"status": "ok", "chunks": <number of indexed chunks>}` |
| `POST /search` | Returns the top `k` chunks for a query, as in [Search](#2-search) |
| `POST /ask` | Answers a query from the top `k` chunks with Ollama, as in [Ask](#3-ask) |

`/search` and `/ask` take the same JSON body; `k` (default `5`, at least 1) and `mode` (`dense`,
`bm25` or `hybrid`; default `dense`) are optional:

```sh
curl -s localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "What is our parental leave policy?", "k": 3, "mode": "hybrid"}'
```

```json
{"results": [{"source": "hr/doc_123.md", "text": "...", "score": 0.033}]}
```

`/ask` returns the answer and the chunks it was generated from, numbered by position, so a
citation like `[2]` refers to `sources[1]`:

```json
{"answer": "Parental leave is ... [1]", "sources": [{"source": "hr/doc_123.md", "text": "...", "score": 0.812}]}
```

A blank query, a `k` below 1 or an unknown `mode` returns `422`. If Ollama is unreachable or
replies unexpectedly, `/ask` returns `502`.

## Docker

Docker is for running the API, not for development. Build the index, search, ask and
evaluate locally with `uv run ...` as above. The image runs `techrag-ingest` once at build
time and does not include `eval/`, so to pick up changes to `data/quicktest/` or the code you rebuild
the image rather than re-ingesting inside a container.

```sh
docker compose up --build
docker compose exec ollama ollama pull llama3.2:3b   # once
```

Builds the API image and the web UI image and starts them alongside an Ollama container. The
web UI is on `http://localhost:8080` (nginx serves the built React app from [web/](web/) and
forwards `/api/*` to the API), and the API is on `http://localhost:8000` (see
[Serve](#4-serve) for the endpoints). The image runs
`techrag-ingest` on the [sample documents](#sample-documents) at build time and serves that index
(`.index/quicktest`), so the index and the embedding model are baked in and the container needs no
network access to the Hugging Face Hub at runtime.
Rebuild (`docker compose up --build`) after changing the docs in `data/quicktest/`.

- `/ask` needs the Ollama model to be pulled into the `ollama` service, as above. It is stored
  in the `ollama` volume, so this is only needed once. `/search` and `/healthz` work without it.
- The container listens on `0.0.0.0` and runs as a non-root user. Extra `techrag-serve`
  options (such as `--llm`) can be added under `command:` in
  [docker-compose.yml](docker-compose.yml); the existing `--ollama-url` points at the
  `ollama` service.
- The image has a healthcheck that polls `/healthz`.

To build and run the API image on its own:

```sh
docker build -t techrag .
docker run --rm -p 8000:8000 techrag --ollama-url http://host.docker.internal:11434
```

`host.docker.internal` works on Docker Desktop; on Linux add
`--add-host host.docker.internal:host-gateway`.

### Sample documents

[data/quicktest/](data/quicktest/) holds five short, fictional company documents, so the image
builds from a fresh clone without the benchmark or access to the DVC remote. They are for checking
that the app works, not for measuring retrieval or answer quality (see [Results](#results) for
that).

| Document | Example question |
| --- | --- |
| [hr/parental_leave.md](data/quicktest/hr/parental_leave.md) | What is our parental leave policy? |
| [hr/time_off.md](data/quicktest/hr/time_off.md) | How many vacation days do I get? |
| [engineering/deployments.md](data/quicktest/engineering/deployments.md) | How do I roll back a bad release? |
| [engineering/incident_response.md](data/quicktest/engineering/incident_response.md) | How fast must we respond to a SEV1? |
| [it/security.md](data/quicktest/it/security.md) | My laptop was stolen, what should I do? |

CI builds both images, starts the API and web containers without Ollama, and checks through the web
UI's proxy that the parental leave question ranks `hr/parental_leave.md` first. Keep that true when
you edit these documents.

## Development

```sh
uv run pytest        # tests
uv run ruff check    # lint
```

## Layout

```
.index/            Indexes built by techrag-ingest (not in git; DVC versions those from dvc.yaml)
data/subsets/      Benchmark subsets built by techrag-subset (versioned by DVC, not git)
data/external/     Downloaded datasets, e.g. EnterpriseRAG-Bench (git-ignored)
data/quicktest/    Fictional sample documents that the Docker image indexes
dvc.yaml           Pipeline: benchmark to subsets to indexes; dvc.lock records what it built
params.yaml        Seed and sizes for the subset stages; chunking and embedding model for ingest
docs/              Notes on the EnterpriseRAG-Bench data and question types
eval/              Generated results and reports
src/techrag/
  api.py             FastAPI app serving search and ask
  common/
    config.py        Shared defaults (models, paths, Ollama URL) and the run manifest schema
    dvc_version.py   The DVC version of a data or index directory, checked against dvc.lock
    ollama.py        Minimal Ollama chat client
    tracking.py      MLflow runs: parameters, tags, metrics and artifacts, or a no-op when off
  core/
    ingest.py        Load, chunk, and store documents
    embed.py         Load the embedding model and embed texts
    retrieve.py      Query the index (dense, BM25 or hybrid)
    bm25.py          BM25 keyword ranking
    generate.py      Answer a question from retrieved chunks with Ollama
  benchmarks/
    bench.py         Load EnterpriseRAG-Bench, build the dev subset, sample questions
  eval/
    recall.py        Document-level retrieval recall on the benchmark questions
    judge.py         LLM judge (correctness x completeness) and its self-test
  reasoning/
    harness.py       Shared run, grade, log and report machinery, and manifest helpers
    baseline.py      Single-shot RAG baseline, graded and logged
    agent.py         Agentic search loop (search / read_doc tools), graded and logged
    metrics.py       Metrics and the agent trace to log to MLflow from a run's records
    compare.py       Paired comparison of two result files with a bootstrap CI
tests/
.github/workflows/ CI: ruff and pytest; Docker image builds and a search smoke test
Dockerfile         Image with the index and embedding model baked in
docker-compose.yml Web UI and API, plus an Ollama server
```
