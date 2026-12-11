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

CREATE TABLE results (
    run_id            integer NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    question_id       text NOT NULL REFERENCES questions(question_id),
    answer            text NOT NULL,
    sources           text[] NOT NULL,
    gold_found        float,
    answer_seconds    float NOT NULL,
    facts_met         boolean[],
    prohibitions      boolean[],
    contradiction     text,
    reason            text,
    correctness       float,
    completeness      float,
    score             float,
    error             text,
    steps             integer NOT NULL,
    tokens            integer NOT NULL,
    stop              text NOT NULL,
    trace             jsonb NOT NULL,
    PRIMARY KEY (run_id, question_id)
);

CREATE INDEX ON results(question_id);