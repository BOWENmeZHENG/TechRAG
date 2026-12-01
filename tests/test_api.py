from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from techrag import api as api_module
from techrag.api import Dataset, create_app, find_datasets
from techrag.common.config import MAX_STEPS
from techrag.core import embed as embed_module
from techrag.core.ingest import Chunk, embed_and_store
from techrag.core.retrieve import QUERY_PREFIX, Retriever
from techrag.reasoning.agent import DocStore, Reply, ToolCall


class FakeSentenceTransformer:
    """Stand-in for SentenceTransformer: maps known texts to fixed vectors."""

    vectors = {
        "alpha": [1.0, 0.0, 0.0],
        "beta": [0.0, 1.0, 0.0],
        "gamma": [0.0, 0.0, 1.0],
        QUERY_PREFIX + "find beta": [0.0, 3.0, 1.0],
        QUERY_PREFIX + "gamma": [0.0, 0.0, 1.0],
    }
    loads = 0

    def __init__(self, model_name: str) -> None:
        type(self).loads += 1

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        out = np.array([self.vectors[t] for t in texts], dtype=np.float64)
        if kwargs.get("normalize_embeddings"):
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(embed_module, "SentenceTransformer", FakeSentenceTransformer)
    monkeypatch.setattr(FakeSentenceTransformer, "loads", 0)
    embed_module.load_model.cache_clear()  # don't reuse a model cached by another test
    yield
    embed_module.load_model.cache_clear()  # don't leak the fake into other tests


@pytest.fixture
def retriever(tmp_path: Path, fake_model) -> Retriever:
    chunks = [
        Chunk(Path("a.md"), "alpha"),
        Chunk(Path("sub/b.md"), "beta"),
        Chunk(Path("sub/b.md"), "gamma"),
    ]
    embed_and_store(chunks, index_dir=tmp_path)
    retriever = Retriever(tmp_path)
    retriever.warm_up()
    return retriever


@pytest.fixture
def docs(tmp_path: Path) -> DocStore:
    # Only sub/b.md: the index also has a.md, which the store does not know.
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "sub" / "b.md").write_text("# Beta notes\n\nbeta\ngamma")
    return DocStore(tmp_path / "docs")


def search_then_answer(query: str):
    """A fake agent model: searches for ``query``, then answers with what the search returned."""

    def chat(messages: Sequence[dict], tools: Sequence[dict] | None) -> Reply:
        if messages[-1]["role"] == "tool":
            return Reply(f"  found: {messages[-1]['content'].splitlines()[0]}  ")
        return Reply("Searching.", (ToolCall("search", {"query": query}),))

    return chat


@pytest.fixture
def client(retriever: Retriever, docs: DocStore) -> TestClient:
    return TestClient(create_app(retriever, docs, search_then_answer("find beta")))


def test_healthz_reports_chunk_count(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks": 3}


def test_search_returns_best_match_first(client: TestClient) -> None:
    response = client.post("/search", json={"query": "find beta", "k": 2})

    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["text"] for r in results] == ["beta", "gamma"]
    assert results[0]["source"] == "sub/b.md"
    assert results[0]["score"] == pytest.approx(3 / np.sqrt(10))


def test_search_defaults_to_dense_with_k_5(client: TestClient) -> None:
    response = client.post("/search", json={"query": "find beta"})

    assert [r["text"] for r in response.json()["results"]] == ["beta", "gamma", "alpha"]


def test_search_honours_mode(client: TestClient) -> None:
    response = client.post("/search", json={"query": "gamma", "mode": "bm25"})

    assert [r["text"] for r in response.json()["results"]] == ["gamma"]


def test_ask_runs_the_agent_and_returns_what_it_saw(client: TestClient) -> None:
    response = client.post("/ask", json={"query": "What is beta?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "found: 1 documents for 'find beta':",
        "sources": [
            {"doc_id": "b", "source_type": "sub", "title": "Beta notes"},
            {"doc_id": "a", "source_type": None, "title": None},
        ],
        "steps": 2,
        "stop": "answered",
    }


@pytest.mark.parametrize(
    ("body", "mode"),
    [({}, "hybrid"), ({"mode": "dense"}, "dense"), ({"mode": "bm25"}, "bm25")],
)
def test_ask_searches_in_the_requested_mode(
    retriever: Retriever,
    docs: DocStore,
    monkeypatch: pytest.MonkeyPatch,
    body: dict,
    mode: str,
) -> None:
    modes: list[str] = []
    search = retriever.search

    def spy(query: str, k: int, mode: str):
        modes.append(mode)
        return search(query, k, mode)

    monkeypatch.setattr(retriever, "search", spy)
    client = TestClient(create_app(retriever, docs, search_then_answer("gamma")))

    assert client.post("/ask", json={"query": "q", **body}).status_code == 200
    assert modes == [mode]


def test_ask_makes_the_agent_answer_after_its_step_budget(
    retriever: Retriever, docs: DocStore
) -> None:
    def never_done(messages: Sequence[dict], tools: Sequence[dict] | None) -> Reply:
        if tools is None:
            return Reply("best guess")
        return Reply("", (ToolCall("search", {"query": "find beta"}),))

    client = TestClient(create_app(retriever, docs, never_done))

    body = client.post("/ask", json={"query": "q"}).json()

    assert (body["answer"], body["steps"], body["stop"]) == ("best guess", MAX_STEPS, "max_steps")


@pytest.mark.parametrize(
    "body",
    [{}, {"query": ""}, {"query": "   "}, {"query": "find beta", "mode": "nope"}],
)
@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_invalid_request_is_rejected(client: TestClient, path: str, body: dict) -> None:
    assert client.post(path, json=body).status_code == 422


def test_search_rejects_a_k_below_one(client: TestClient) -> None:
    assert client.post("/search", json={"query": "find beta", "k": 0}).status_code == 422


@pytest.mark.parametrize("error", [ConnectionRefusedError("refused"), ValueError("bad reply")])
def test_ask_returns_502_when_the_model_fails(
    retriever: Retriever, docs: DocStore, error: Exception
) -> None:
    def failing_chat(messages: Sequence[dict], tools: Sequence[dict] | None) -> Reply:
        raise error

    client = TestClient(create_app(retriever, docs, failing_chat))

    response = client.post("/ask", json={"query": "find beta"})

    assert response.status_code == 502
    assert str(error) in response.json()["detail"]


def test_serve_refuses_a_folder_without_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["techrag-serve", "--subset", str(tmp_path)])
    monkeypatch.setattr(api_module.uvicorn, "run", lambda *a, **kw: pytest.fail("served"))

    with pytest.raises(SystemExit, match="no documents found"):
        api_module.main()


def test_model_is_loaded_once_across_requests(client: TestClient) -> None:
    # The retriever fixture already warmed the model up: later requests must reuse it.
    assert FakeSentenceTransformer.loads == 1

    for _ in range(3):
        client.post("/search", json={"query": "find beta"})

    assert FakeSentenceTransformer.loads == 1


@pytest.fixture
def other(tmp_path: Path, fake_model) -> tuple[Path, Path]:
    """A subsets folder and an indexes folder holding one dataset, ``small``."""
    subsets, indexes = tmp_path / "subsets", tmp_path / "indexes"
    (subsets / "small" / "wiki").mkdir(parents=True)
    (subsets / "small" / "wiki" / "c.md").write_text("# Gamma notes\n\ngamma")
    (subsets / "unindexed").mkdir()
    embed_and_store([Chunk(Path("wiki/c.md"), "gamma")], index_dir=indexes / "small")
    return subsets, indexes


@pytest.fixture
def two_datasets(retriever: Retriever, docs: DocStore, other: tuple[Path, Path]) -> TestClient:
    others = find_datasets(*other, "fake-model")
    chat = search_then_answer("gamma")
    return TestClient(create_app(retriever, docs, chat, "main", others))


def test_find_datasets_needs_both_a_subset_and_its_index(other: tuple[Path, Path]) -> None:
    subsets, indexes = other

    assert list(find_datasets(subsets, indexes, "fake-model")) == ["small"]
    assert find_datasets(subsets / "missing", indexes, "fake-model") == {}


def test_datasets_lists_the_default_first(two_datasets: TestClient) -> None:
    response = two_datasets.get("/datasets")

    assert response.json() == {"default": "main", "datasets": ["main", "small"]}


@pytest.mark.parametrize(("name", "chunks"), [("main", 3), ("small", 1)])
def test_dataset_reports_its_chunk_count(two_datasets: TestClient, name: str, chunks: int) -> None:
    response = two_datasets.get(f"/datasets/{name}")

    assert response.json() == {"name": name, "chunks": chunks}


@pytest.mark.parametrize(
    ("body", "source"),
    [({}, "sub/b.md"), ({"dataset": "main"}, "sub/b.md"), ({"dataset": "small"}, "wiki/c.md")],
)
def test_search_uses_the_requested_dataset(
    two_datasets: TestClient, body: dict, source: str
) -> None:
    response = two_datasets.post("/search", json={"query": "gamma", "k": 1, **body})

    assert [r["source"] for r in response.json()["results"]] == [source]


def test_ask_reads_the_requested_dataset(two_datasets: TestClient) -> None:
    response = two_datasets.post("/ask", json={"query": "q", "dataset": "small"})

    assert response.json()["sources"] == [
        {"doc_id": "c", "source_type": "wiki", "title": "Gamma notes"}
    ]


@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_unknown_dataset_is_not_found(two_datasets: TestClient, path: str) -> None:
    response = two_datasets.post(path, json={"query": "gamma", "dataset": "nope"})

    assert response.status_code == 404
    assert two_datasets.get("/datasets/nope").status_code == 404


def test_a_dataset_is_loaded_once_when_first_requested(
    retriever: Retriever, docs: DocStore
) -> None:
    loads: list[str] = []

    def load() -> Dataset:
        loads.append("small")
        return Dataset(retriever, docs)

    client = TestClient(
        create_app(retriever, docs, search_then_answer("gamma"), "main", {"small": load})
    )
    assert loads == []

    for _ in range(2):
        client.post("/search", json={"query": "gamma", "dataset": "small"})

    assert loads == ["small"]


def test_dataset_that_cannot_be_loaded_is_reported(retriever: Retriever, docs: DocStore) -> None:
    def load() -> Dataset:
        raise ValueError("no documents found")

    client = TestClient(
        create_app(retriever, docs, search_then_answer("gamma"), "main", {"empty": load})
    )

    response = client.get("/datasets/empty")

    assert response.status_code == 500
    assert response.json()["detail"] == "Cannot load dataset empty: no documents found"
