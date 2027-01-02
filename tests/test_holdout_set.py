import json
from pathlib import Path

from ai_support_desk import classify_llm

DATA = Path(__file__).resolve().parent.parent / "data"
ALLOWED = {"support", "spam", "unrelated"}


def load(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_holdout_is_valid():
    rows = load("holdout_set.jsonl")
    assert len(rows) >= 10
    assert {r["expected"] for r in rows} == ALLOWED
    assert len({r["id"] for r in rows}) == len(rows)


def test_holdout_does_not_overlap_the_golden_set():
    golden_ids = {r["id"] for r in load("golden_set.jsonl")}
    assert golden_ids.isdisjoint({r["id"] for r in load("holdout_set.jsonl")})


def test_few_shot_examples_are_not_in_any_eval_set():
    rows = load("golden_set.jsonl") + load("holdout_set.jsonl")
    seen = {f"{r['subject']}. {r['body']}".lower() for r in rows}
    for subject, body, _ in classify_llm.EXAMPLES:
        assert f"{subject}. {body}".lower() not in seen