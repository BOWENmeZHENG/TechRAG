import json
import os
from pathlib import Path

import psycopg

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


if __name__ == "__main__":
    with psycopg.connect(DB_URL) as conn:
        load_questions(conn, Path("data/subsets/dev_1000/questions.jsonl"))
