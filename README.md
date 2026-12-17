# TechRAG

[![CI/CD](https://github.com/BOWENmeZHENG/TechRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/BOWENmeZHENG/TechRAG/actions/workflows/ci.yml)

**Agentic retrieval-augmented generation for enterprise search.** Instead of retrieving once, a
reasoning LLM directs its own research: it decides what to search for, which documents to read and
when it has enough evidence to answer.

On 500 questions from [EnterpriseRAG-Bench](#running-the-project), the agent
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
  Docker Compose. GitHub Actions tests and smoke-tests it, then publishes multi-architecture
  (amd64 and arm64) images to GitHub Container Registry after every merge to `main`.

**Tech stack:** Python · FastAPI · React · TypeScript · Docker · CI/CD with GitHub Actions · MLflow · DVC · PostgreSQL · AWS

## Workflow

The agent works in a loop of thought, action and observation. It weighs what it knows and what is
still missing, then calls `search` to locate evidence across the corpus or `read_doc` to read one
document in depth. Each result is added to its context, and the cycle repeats until the evidence is
sufficient for a final answer. If it reaches the step or context limit first, it must answer from
what it has found. A repeated identical call is not run again.

| Tool | What it returns |
| --- | --- |
| `search(query, k)` | Excerpts from up to `k` matching documents (default 8, at most 15), with their ids and titles |
| `read_doc(doc_id, start)` | One 6,000-character page of a document, from character `start` |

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
| Ollama, installed and running | The agent, the baseline, the judge and the containerized app |
| Docker with Compose | The containerized app and the evaluation database |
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

## Running the project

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

Run the agent and the single-shot baseline on all 500 questions:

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

Ask the agent a question of your own. It prints each search and read, then the answer, without
grading or saving anything:

```sh
uv run techrag-agent --ask "your question"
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

## Evaluation database

Questions, runs and per-question results can be loaded into PostgreSQL and compared with SQL. The
tables are defined in [db/schema.sql](db/schema.sql).

Set a database password in `.env` (ignored by Git), as `PGPASSWORD=<your password>`;
[.env.example](.env.example) shows the format. Then start the database, and create the tables the
first time:

```sh
docker compose up -d --wait db
docker compose exec -T db psql -U techrag < db/schema.sql
```

Load a run by giving its manifest. The results file with the same name must be next to it:

```sh
uv run --env-file .env --group db python -m techrag.db eval/agent2k_q500.manifest.json
```

Loading a run again adds nothing and leaves existing rows unchanged. Use `--questions` to choose
the questions file, and set `DATABASE_URL` to use a different database.

Open a SQL shell with `docker compose exec db psql -U techrag`. The data is kept in a Docker
volume, which `docker compose down -v` deletes.

## Docker

Use Docker to run the app, and `uv run` for development and evaluation. By default, the app searches
[data/quicktest/](data/quicktest/), not the benchmark: five short, fictional company documents on
HR, engineering and IT. They are for checking that the app works, not for measuring retrieval or
answer quality (see [Results](#results) for that). You can also choose a benchmark subset, as
described below.

With Ollama running on your machine and the model pulled:

```sh
docker compose up --build -d
```

Open the web UI at `http://localhost:8080`, enter a question such as "What is our parental leave
policy?", and choose:

- **Ask:** the agent researches the question, then shows its answer and the documents it saw.
- **Search only:** see the best-matching passages and their scores, without calling the language
  model.

Both can use dense (embedding), BM25 (keyword) or hybrid search. The same features are available
through the API's `POST /ask` and `POST /search`; try them at `http://localhost:8000/docs`.

Answers are slow if Ollama has no GPU, since each question takes several model calls. After changing
code or documents, run the command again to rebuild.

To search a benchmark subset, pick it from the **Dataset** menu, or set `dataset` in an API request
(`GET /datasets` lists the names). A subset is offered if it is in `data/subsets/` and has an index of
the same name in `.index/`: build both (see [Running the project](#running-the-project)) or pull them
with DVC (see [Experiment tracking](#experiment-tracking)). They are read from your machine, not
built into the image. After adding or rebuilding one, run `docker compose restart techrag`.

### Run the published images

Every merge to `main` that passes the tests and the smoke test is published to GitHub Container
Registry as [techrag-api](https://github.com/BOWENmeZHENG/TechRAG/pkgs/container/techrag-api) and
[techrag-web](https://github.com/BOWENmeZHENG/TechRAG/pkgs/container/techrag-web), for amd64 and
arm64. To run the app without cloning the repository or building anything, download
[docker-compose.yml](docker-compose.yml) into an empty folder, with Ollama running and the model
pulled, and run:

```sh
docker compose pull
docker compose up -d
```

Then open `http://localhost:8080`. This searches the sample documents built into the image; the
benchmark subsets need the repository's `data/` and `.index/` folders (see above).

Each image has these tags:

| Tag | Meaning |
| --- | --- |
| `latest` | The newest build of `main` |
| `sha-<commit>` | The build of one specific commit |
| `1.2.3`, `1.2` | A release, published when a `v1.2.3` git tag is pushed |

To use a fixed version, change the tag in `image:` in the compose file.

Other common commands:

```sh
docker compose ps               # list running containers and their status
docker compose logs -f          # follow the logs (Ctrl+C to quit)
docker compose logs -f techrag  # follow only the API's logs
docker compose restart          # restart the containers, without rebuilding
docker compose stop             # stop the containers but keep them
docker compose start            # start stopped containers again
docker compose down             # stop and remove the containers
```

<!-- ### Sample documents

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
you edit these documents. -->
