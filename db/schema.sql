CREATE TABLE questions (
    question_id       text PRIMARY KEY,
    question_type     text NOT NULL,
    question          text NOT NULL,
    expected_doc_ids  text[] NOT NULL,
    gold_answer       text NOT NULL,
    answer_facts      text[] NOT NULL
);