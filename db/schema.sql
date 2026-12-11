CREATE TABLE questions (
    question_id       text PRIMARY KEY,
    question_type     text NOT NULL,
    question          text NOT NULL,
    expected_doc_ids  text[] NOT NULL,
    gold_answer       text NOT NULL,
    answer_facts      text[] NOT NULL
);

CREATE TABLE runs (
    run_id            integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_name          text NOT NULL UNIQUE,
    system            text NOT NULL CHECK (system IN ('baseline', 'agent')),
    git_sha           text,
    run_at            timestamptz,
    model_name        text,
    retrieval_mode    text CHECK (retrieval_mode IN ('dense', 'bm25', 'hybrid')),
    retrieval_top_k   integer,
    embedding_model   text,
    max_agent_steps   integer,
    subset_name       text,
    manifest          jsonb
);