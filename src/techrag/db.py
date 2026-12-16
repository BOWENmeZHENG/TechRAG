"""Load benchmark questions and run manifests into the Postgres evaluation database.

The tables are defined in ``db/schema.sql``. The database is the one named by ``DATABASE_URL``,
or the local development database if that is not set.
"""

import json
import os
from pathlib import Path

import psycopg

from techrag.common.config import RunConfig

DB_URL = os.environ.get("DATABASE_URL", "postgresql://techrag:techrag@127.0.0.1:5432/techrag")


def load_questions(conn: psycopg.Connection, path: Path) -> None:
    """Insert the questions in ``path`` into the ``questions`` table.

    A question whose ``question_id`` is already in the table is left unchanged, so loading the
    same file again is safe. Nothing is committed here; that is up to the caller.

    Args:
        conn: Open connection to the database.
        path: JSON Lines file of questions, such as a subset's ``questions.jsonl``.

    Raises:
        OSError: If ``path`` cannot be read.
        ValueError: If a line is not valid JSON.
        psycopg.Error: If the database rejects the insert.
    """
    sql = """
        INSERT INTO questions (
            question_id, question_type, question,
            expected_doc_ids, gold_answer, answer_facts
        )
        VALUES (
            %(question_id)s, %(question_type)s, %(question)s,
            %(expected_doc_ids)s, %(gold_answer)s, %(answer_facts)s
        )
        ON CONFLICT (question_id) DO NOTHING
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)


def load_runs(conn: psycopg.Connection, manifest_path: Path) -> int | None:
    """Insert the run described by ``manifest_path`` into the ``runs`` table.

    A run whose ``run_name`` is already in the table is left unchanged, even if the manifest now
    holds different settings. Nothing is committed here; that is up to the caller.

    Args:
        conn: Open connection to the database.
        manifest_path: A run's manifest, the ``.manifest.json`` file saved next to its results.

    Returns:
        The ``run_id`` of the new row, or None if the run name was already loaded.

    Raises:
        OSError: If ``manifest_path`` cannot be read.
        ValueError: If the file is not a valid manifest.
        psycopg.Error: If the database rejects the insert.
    """
    cfg = RunConfig.load(manifest_path)
    row = {
        "run_name": cfg.metadata.run_name,
        "system": cfg.system,
        "git_sha": cfg.metadata.git_sha,
        "run_at": cfg.metadata.timestamp,
        "model_name": cfg.llm.model_name,
        "retrieval_mode": cfg.retrieval.mode,
        "retrieval_top_k": cfg.retrieval.k,
        "embedding_model": cfg.retrieval.embedding_model,
        "max_agent_steps": cfg.agent.max_steps if cfg.system == "agent" else None,
        "subset_name": cfg.data.subset_name,
        "manifest": cfg.model_dump_json(),
    }
    sql = """
        INSERT INTO runs (
            run_name, system, git_sha, run_at, model_name, retrieval_mode,
            retrieval_top_k, embedding_model, max_agent_steps, subset_name, manifest
        )
        VALUES (
            %(run_name)s, %(system)s, %(git_sha)s, %(run_at)s, %(model_name)s,
            %(retrieval_mode)s, %(retrieval_top_k)s,
            %(embedding_model)s, %(max_agent_steps)s, %(subset_name)s, %(manifest)s
        )
        ON CONFLICT (run_name) DO NOTHING
        RETURNING run_id
    """
    with conn.cursor() as cur:
        cur.execute(sql, row)
        inserted = cur.fetchone()
    return inserted[0] if inserted else None


if __name__ == "__main__":
    with psycopg.connect(DB_URL) as conn:
        # load_questions(conn, Path("data/subsets/dev_1000/questions.jsonl"))
        run_id = load_runs(conn, Path("eval/agent4k_q500.manifest.json"))
        if run_id is None:
            print("Run already loaded; nothing inserted")
        else:
            print(f"Inserted run_id: {run_id}")
