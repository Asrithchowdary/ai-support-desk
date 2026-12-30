import json
import sys
import textwrap
from pathlib import Path

from ai_support_desk.nlp import detect_language, translate_to_english, zero_shot_top

sys.stdout.reconfigure(encoding="utf-8")  # Windows console fix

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
    label_right = 0
    decision_right = 0
    false_drops = 0
    false_keeps = 0
    support_total = 0
    mistakes = []
    for row, text in zip(rows, texts):
        label, score = zero_shot_top(text, labels, template)
        got = mapping[label]
        expected = row["expected"]
        if expected == "support":
            support_total += 1
        if got == expected:
            label_right += 1
        keep_ok = (got == "support") == (expected == "support")
        if keep_ok:
            decision_right += 1
        elif expected == "support":
            false_drops += 1
        else:
            false_keeps += 1
        if got != expected:
            flag = "  " if keep_ok else "!!"
            body = textwrap.fill(text, width=100, initial_indent="      ", subsequent_indent="      ")
            mistakes.append(f"{flag} #{row['id']} expected={expected} got={got} ({score:.2f})\n{body}")
    n = len(rows)
    print(f"\n== {name} ==")
    print(f"label accuracy:    {label_right}/{n} ({label_right / n:.0%})")
    print(f"keep/drop correct: {decision_right}/{n} ({decision_right / n:.0%})")
    print(f"real tickets wrongly dropped: {false_drops}/{support_total}")
    print(f"junk wrongly kept: {false_keeps}")
    for line in mistakes:
        print(line)


def main():
    rows = load_golden()
    print(f"Loaded {len(rows)} golden emails. Translating...")
    texts = to_english(rows)
    for name, (mapping, template) in VARIANTS.items():
        evaluate(name, rows, texts, mapping, template)


main()