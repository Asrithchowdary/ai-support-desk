import json
from pathlib import Path

GOLDEN = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"
ALLOWED = {"support", "spam", "unrelated"}


def load():
    with GOLDEN.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_golden_set_is_valid():
    rows = load()
    assert len(rows) >= 20
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["expected"] in ALLOWED
        assert r["subject"].strip() and r["body"].strip()


def test_golden_set_covers_all_categories():
    assert {r["expected"] for r in load()} == ALLOWED