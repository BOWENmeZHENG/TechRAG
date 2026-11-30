"""Serve TechRAG search and question answering over HTTP."""

import argparse
import sys
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Request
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


class SearchRequest(BaseModel):
    """Body of ``POST /search``."""

    query: Query
    k: int = Field(5, ge=1, description="number of chunks to return")
    mode: Mode = "dense"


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
    """Response of ``GET /healthz``: service status and the number of indexed chunks."""

    status: str
    chunks: int


def create_app(retriever: Retriever, docs: DocStore, chat: AgentChat) -> FastAPI:
    """Return an app that searches ``retriever`` and answers questions with the agent.

    ``retriever`` and ``docs`` are loaded once by the caller and shared by every request, so the
    index and embedding model are not reloaded per call. ``/ask`` runs
    :func:`techrag.reasoning.agent.run_agent` with its default step and context limits.

    Args:
        retriever: Loaded index used by ``/search``, ``/ask`` and ``/healthz``.
        docs: The documents the index was built from, which the agent reads.
        chat: Function that sends the conversation and tool schemas to the agent's model.

    Returns:
        A FastAPI app exposing ``GET /healthz``, ``POST /search`` and ``POST /ask``.
    """
    app = FastAPI(title="TechRAG")
    app.state.retriever = retriever

    # These are plain ``def`` handlers so FastAPI runs them in a worker thread; embedding and
    # waiting on Ollama would otherwise block the event loop.

    @app.get("/healthz")
    def healthz(request: Request) -> HealthResponse:
        return HealthResponse(status="ok", chunks=len(request.app.state.retriever))

    @app.post("/search")
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        results = request.app.state.retriever.search(body.query, body.k, body.mode)
        return SearchResponse(results=[Source.from_result(r) for r in results])

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        retriever = request.app.state.retriever
        tools = Tools(lambda query, k: retriever.search(query, k, body.mode), docs)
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
        "--embedding-model", default=EMBEDDING_MODEL, help="must match the ingest model"
    )
    parser.add_argument("--llm", default=AGENT_MODEL, help="Ollama model that does the research")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args = parser.parse_args()

    docs = DocStore(args.subset)
    if not len(docs):
        sys.exit(f"error: no documents found in {args.subset}")
    try:
        retriever = Retriever(args.index_dir, args.embedding_model)
        retriever.warm_up()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    chat = ollama_agent_chat(args.llm, args.ollama_url)
    uvicorn.run(create_app(retriever, docs, chat), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
