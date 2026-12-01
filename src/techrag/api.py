"""Serve TechRAG search and question answering over HTTP."""

import argparse
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from techrag.common.config import EMBEDDING_MODEL, INDEX_DIR, OLLAMA_URL, SUBSET_DIR
from techrag.core.retrieve import Mode, Result, Retriever
from techrag.reasoning.agent import (
    AGENT_MODEL,
    AgentChat,
    DocStore,
    Tools,
    ollama_agent_chat,
    run_agent,
)

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DatasetName = Annotated[
    str | None, Field(description="a name from GET /datasets; null is the default dataset")
]


@dataclass(frozen=True)
class Dataset:
    """A loaded index and the documents it was built from."""

    retriever: Retriever
    docs: DocStore


DatasetLoader = Callable[[], Dataset]


class SearchRequest(BaseModel):
    """Body of ``POST /search``."""

    query: Query
    k: int = Field(5, ge=1, description="number of chunks to return")
    mode: Mode = "dense"
    dataset: DatasetName = None


class Source(BaseModel):
    """A retrieved chunk as returned over HTTP."""

    source: str = Field(description="path of the document, relative to the data directory")
    text: str
    score: float = Field(description="comparable only within one query and mode")

    @classmethod
    def from_result(cls, result: Result) -> "Source":
        """Convert a retrieval ``result`` to its HTTP representation."""
        return cls(source=result.source.as_posix(), text=result.text, score=result.score)


class SearchResponse(BaseModel):
    """Response of ``POST /search``: the matching chunks, best first."""

    results: list[Source]


class AskRequest(BaseModel):
    """Body of ``POST /ask``. The agent chooses how many documents each of its searches shows."""

    query: Query
    mode: Mode = Field("hybrid", description="ranking method of the agent's searches")
    dataset: DatasetName = None


class Document(BaseModel):
    """A document the agent was shown while researching."""

    doc_id: str
    source_type: str | None = Field(description="null if not in the documents folder")
    title: str | None = Field(description="null if not in the documents folder")

    @classmethod
    def from_store(cls, doc_id: str, docs: DocStore) -> "Document":
        """Describe the document ``doc_id`` using what ``docs`` knows about it."""
        if doc_id not in docs:  # the index was built from other documents
            return cls(doc_id=doc_id, source_type=None, title=None)
        return cls(doc_id=doc_id, source_type=docs.source_type(doc_id), title=docs.title(doc_id))


class AskResponse(BaseModel):
    """Response of ``POST /ask``: the agent's answer and how it got there."""

    answer: str = Field(description="empty if the model gave no answer")
    sources: list[Document] = Field(description="documents seen, in order of first appearance")
    steps: int = Field(description="model turns taken, not counting a forced final answer")
    stop: str = Field(
        description="answered, or why the agent had to answer: max_steps, context or empty"
    )


class HealthResponse(BaseModel):
    """Response of ``GET /healthz``: status and the default dataset's number of indexed chunks."""

    status: str
    chunks: int


class DatasetsResponse(BaseModel):
    """Response of ``GET /datasets``: the datasets that can be searched."""

    default: str
    datasets: list[str] = Field(description="every dataset's name, the default one first")


class DatasetResponse(BaseModel):
    """Response of ``GET /datasets/{name}``: one loaded dataset."""

    name: str
    chunks: int


def load_dataset(subset: Path, index_dir: Path, embedding_model: str) -> Dataset:
    """Load the documents in ``subset`` and their index, ready to search.

    Args:
        subset: Folder holding ``<source_type>/<doc_id>.md`` files.
        index_dir: Folder holding the index that ingest built from those documents.
        embedding_model: Model that embeds queries. Must match the ingest model.

    Returns:
        The loaded dataset.

    Raises:
        FileNotFoundError: If ``index_dir`` does not contain an index built by ingest.
        ValueError: If ``subset`` has no documents, or the index is inconsistent.
    """
    docs = DocStore(subset)
    if not len(docs):
        raise ValueError(f"no documents found in {subset}")
    retriever = Retriever(index_dir, embedding_model)
    retriever.warm_up()
    return Dataset(retriever, docs)


def find_datasets(
    subsets_dir: Path, indexes_dir: Path, embedding_model: str
) -> dict[str, DatasetLoader]:
    """Return a loader for each folder in ``subsets_dir`` that has an index of the same name.

    Nothing is read until a loader is called.

    Args:
        subsets_dir: Folder of subsets. It need not exist.
        indexes_dir: Folder holding one index folder per subset.
        embedding_model: Model that embeds queries. Must match the ingest model.

    Returns:
        Loaders by subset name, in name order.
    """
    return {
        subset.name: partial(load_dataset, subset, indexes_dir / subset.name, embedding_model)
        for subset in sorted(subsets_dir.glob("*"))
        if (indexes_dir / subset.name / "index.faiss").is_file() and subset.is_dir()
    }


def create_app(
    retriever: Retriever,
    docs: DocStore,
    chat: AgentChat,
    name: str = "default",
    others: Mapping[str, DatasetLoader] | None = None,
) -> FastAPI:
    """Return an app that searches a dataset and answers questions about it with the agent.

    The default dataset (``retriever`` and ``docs``) is loaded by the caller. Each of ``others``
    is loaded by the first request that names it. Loaded datasets are kept and shared by every
    request, so an index and the embedding model are not reloaded per call. ``/ask`` runs
    :func:`techrag.reasoning.agent.run_agent` with its default step and context limits.

    Args:
        retriever: Loaded index of the default dataset.
        docs: The documents that index was built from, which the agent reads.
        chat: Function that sends the conversation and tool schemas to the agent's model.
        name: Name of the default dataset.
        others: Loaders of further datasets by name. One named ``name`` is ignored.

    Returns:
        A FastAPI app exposing ``GET /healthz``, ``GET /datasets``, ``GET /datasets/{name}``,
        ``POST /search`` and ``POST /ask``.
    """
    app = FastAPI(title="TechRAG")
    loaders = {n: load for n, load in (others or {}).items() if n != name}
    loaded = {name: Dataset(retriever, docs)}
    loading = threading.Lock()

    def dataset(requested: str | None) -> Dataset:
        wanted = name if requested is None else requested
        if wanted not in loaded:
            if wanted not in loaders:
                raise HTTPException(status_code=404, detail=f"Unknown dataset: {wanted}")
            with loading:  # so that concurrent first requests load it only once
                if wanted not in loaded:
                    try:
                        loaded[wanted] = loaders[wanted]()
                    except (OSError, ValueError) as e:
                        detail = f"Cannot load dataset {wanted}: {e}"
                        raise HTTPException(status_code=500, detail=detail) from e
        return loaded[wanted]

    # These are plain ``def`` handlers so FastAPI runs them in a worker thread; embedding and
    # waiting on Ollama would otherwise block the event loop.

    @app.get("/healthz")
    def healthz() -> HealthResponse:
        return HealthResponse(status="ok", chunks=len(retriever))

    @app.get("/datasets")
    def datasets() -> DatasetsResponse:
        return DatasetsResponse(default=name, datasets=[name, *loaders])

    @app.get("/datasets/{requested}")
    def load(requested: str) -> DatasetResponse:
        return DatasetResponse(name=requested, chunks=len(dataset(requested).retriever))

    @app.post("/search")
    def search(body: SearchRequest) -> SearchResponse:
        results = dataset(body.dataset).retriever.search(body.query, body.k, body.mode)
        return SearchResponse(results=[Source.from_result(r) for r in results])

    @app.post("/ask")
    def ask(body: AskRequest) -> AskResponse:
        chosen = dataset(body.dataset)
        docs = chosen.docs
        tools = Tools(lambda query, k: chosen.retriever.search(query, k, body.mode), docs)
        try:
            traj = run_agent(body.query, chat, tools)
        except (OSError, ValueError) as e:  # Ollama unreachable, or an unexpected reply
            raise HTTPException(status_code=502, detail=f"Language model failed: {e}") from e
        return AskResponse(
            answer=traj.answer,
            sources=[Document.from_store(d, docs) for d in traj.docs_seen],
            steps=traj.steps,
            stop=traj.stop,
        )

    return app


def main() -> None:
    """Entry point for the ``techrag-serve`` command."""
    parser = argparse.ArgumentParser(description="Serve the TechRAG API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--subset", type=Path, default=SUBSET_DIR, help="documents the index was built from"
    )
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument(
        "--subsets-dir",
        type=Path,
        help="also offer each subset in this folder that has an index in --indexes-dir",
    )
    parser.add_argument(
        "--indexes-dir",
        type=Path,
        default=INDEX_DIR.parent,
        help="indexes of the --subsets-dir subsets, in folders of the same names",
    )
    parser.add_argument(
        "--embedding-model", default=EMBEDDING_MODEL, help="must match the ingest model"
    )
    parser.add_argument("--llm", default=AGENT_MODEL, help="Ollama model that does the research")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args = parser.parse_args()

    try:
        default = load_dataset(args.subset, args.index_dir, args.embedding_model)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    others = {}
    if args.subsets_dir is not None:
        others = find_datasets(args.subsets_dir, args.indexes_dir, args.embedding_model)
    chat = ollama_agent_chat(args.llm, args.ollama_url)
    app = create_app(default.retriever, default.docs, chat, args.subset.name, others)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
