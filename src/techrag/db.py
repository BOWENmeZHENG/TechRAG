"""Load benchmark questions, run manifests and results into the Postgres evaluation database.

The tables are defined in ``db/schema.sql``. The database is the one named by ``DATABASE_URL``,
or the local development database if that is not set.
"""

import argparse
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


def load_runs(conn: psycopg.Connection, manifest_path: Path) -> int:
    """Insert the run described by ``manifest_path`` into the ``runs`` table.

    A run whose ``run_name`` is already in the table is left unchanged, even if the manifest now
    holds different settings, and the returned ID is that of the existing row. Nothing is
    committed here; that is up to the caller.

    Args:
        conn: Open connection to the database.
        manifest_path: A run's manifest, the ``.manifest.json`` file saved next to its results.

    Returns:
        The ``run_id`` of the row with this run name, whether it was just inserted or not.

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
        found = cur.fetchone()
        if found is None:
            # The insert was skipped, so read the ID of the row that already has this name.
            cur.execute("SELECT run_id FROM runs WHERE run_name = %(run_name)s", row)
            found = cur.fetchone()
    return found[0]


def load_results(conn: psycopg.Connection, results_path: Path, run_id: int) -> None:
    """Insert the per-question results in ``results_path`` into the ``results`` table.

    A result already in the table for this run and question is left unchanged, even if the
    file now holds different scores. Nothing is committed here; that is up to the caller.

    Args:
        conn: Open connection to the database.
        results_path: JSON Lines file with one result per question.
        run_id: ID of the run that produced the results, as returned by ``load_runs``.

    Raises:
        OSError: If ``results_path`` cannot be read.
        ValueError: If a line is not valid JSON.
        KeyError: If a line lacks a required field.
        psycopg.Error: If the database rejects the insert, for example because a question
            is not in the ``questions`` table.
    """
    sql = """
        INSERT INTO results (
            run_id, question_id, answer, sources, gold_found, answer_seconds,
            facts_met, prohibitions, contradiction, reason, correctness,
            completeness, score, error, steps, tokens, stop, trace
        )
        VALUES (
            %(run_id)s, %(question_id)s, %(answer)s, 
            %(sources)s, %(gold_found)s, %(answer_seconds)s,
            %(facts_met)s, %(prohibitions)s, %(contradiction)s, %(reason)s, %(correctness)s,
            %(completeness)s, %(score)s, %(error)s, %(steps)s, %(tokens)s, %(stop)s, %(trace)s
        )
        ON CONFLICT (run_id, question_id) DO NOTHING
    """
    rows = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        verdict = record["verdict"] if record["verdict"] is not None else {}
        row = {
            # Required fields use [] so a missing one raises a KeyError that names it.
            # This matters most for trace: json.dumps(None) is the string "null", which
            # Postgres stores as a JSON null that NOT NULL accepts.
            "run_id": run_id,
            "question_id": record["question_id"],
            "answer": record["answer"],
            "sources": record["sources"],
            "gold_found": record.get("gold_found"),
            "answer_seconds": record["answer_seconds"],
            "facts_met": verdict.get("facts_met"),
            "prohibitions": verdict.get("prohibitions"),
            "contradiction": verdict.get("contradiction"),
            "reason": verdict.get("reason"),
            "correctness": verdict.get("correctness"),
            "completeness": verdict.get("completeness"),
            "score": verdict.get("score"),
            "error": record.get("error"),
            "steps": record["steps"],
            "tokens": record["tokens"],
            "stop": record["stop"],
            "trace": json.dumps(record["trace"]),
        }
        rows.append(row)

    with conn.cursor() as cur:
        cur.executemany(sql, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load one run and its results into Postgres.")
    parser.add_argument("manifest", type=Path, help="path to the run's .manifest.json file")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/subsets/dev_4000/questions.jsonl"),
        help="questions file to load first (default: %(default)s)",
    )
    args = parser.parse_args()

    results_path = args.manifest.with_name(
        args.manifest.name.removesuffix(".manifest.json") + ".jsonl"
    )

    with psycopg.connect(DB_URL) as conn:
        load_questions(conn, args.questions)
        run_id = load_runs(conn, args.manifest)
        load_results(conn, results_path, run_id)
