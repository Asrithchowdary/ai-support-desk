import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from ai_support_desk.nlp import detect_language, translate_to_english, zero_shot_top

GOLDEN = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"

# variant name -> (label wording -> category, hypothesis template)
VARIANTS = {
    "baseline": (
        {
            "customer support request": "support",
            "spam or advertising": "spam",
            "unrelated to customer support": "unrelated",
        },
        None,
    ),
    "descriptive": (
        {
            "a customer asking for help or reporting a problem with an order, payment, product or account": "support",
            "an unsolicited advertisement, scam or phishing message": "spam",
            "a personal or work message that has nothing to do with customer support": "unrelated",
        },
        None,
    ),
    "specific": (
        {
            "billing or refund request": "support",
            "login or technical problem": "support",
            "order or delivery problem": "support",
            "spam or scam": "spam",
            "personal or unrelated message": "unrelated",
        },
        None,
    ),
}

def load_golden():
    with GOLDEN.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def to_english(rows):
    texts = []
    for row in rows:
        text = f"{row['subject']}. {row['body']}"
        lang, _ = detect_language(text)
        try:
            texts.append(translate_to_english(text, lang))
        except ValueError:  # language the translator does not cover
            texts.append(text)
    return texts

def evaluate(name, rows, texts, mapping, template):
    labels = list(mapping)
    right = 0
    support_total = 0
    support_hit = 0
    mistakes = []
    for row, text in zip(rows, texts):
        label, score = zero_shot_top(text, labels, template)
        got = mapping[label]
        expected = row["expected"]
        if expected == "support":
            support_total += 1
            support_hit += got == "support"
        if got == expected:
            right += 1
        else:
            mistakes.append(f"  #{row['id']} expected={expected} got={got} ({score:.2f}): {text[:60]}")
    n = len(rows)
    print(f"\n== {name} ==")
    print(f"accuracy: {right}/{n} ({right / n:.0%})")
    print(f"support recall: {support_hit}/{support_total} ({support_hit / support_total:.0%})")
    for line in mistakes:
        print(line)


def main():
    rows = load_golden()
    print(f"Loaded {len(rows)} golden emails. Translating...")
    texts = to_english(rows)
    for name, (mapping, template) in VARIANTS.items():
        evaluate(name, rows, texts, mapping, template)

main()