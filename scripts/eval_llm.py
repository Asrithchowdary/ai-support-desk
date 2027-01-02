import json
import sys
import textwrap
from pathlib import Path

from ai_support_desk import classify_llm, llm, nlp
from ai_support_desk.settings import env

sys.stdout.reconfigure(encoding="utf-8")  # Windows console fix

DATA = Path(__file__).resolve().parent.parent / "data"
SETS = [("dev, already seen", "golden_set.jsonl"), ("holdout, fresh", "holdout_set.jsonl")]
DETAILS = "--details" in sys.argv
errors = {"llm": 0}


def load(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_english(row):
    # NLLB only, so results never depend on which LLM or translation API is configured
    text = f"{row['subject']}. {row['body']}"
    lang, _ = nlp.detect_language(text)
    try:
        return nlp.translate_with_nllb(text, lang)
    except ValueError:
        return text


def nli(english):
    label, _ = nlp.classify_relevance(english)
    if label in nlp.SUPPORT_LABELS:
        return "support"
    return "spam" if label == "spam or scam" else "unrelated"


def llm_system(few_shot):
    def run(english):
        try:
            return classify_llm.category(english, few_shot=few_shot)
        except llm.LLMError:
            errors["llm"] += 1
            return "unsure"

    return run


SYSTEMS = [("NLI zero-shot", nli), ("LLM zero-shot", llm_system(False)), ("LLM few-shot", llm_system(True))]


def score(rows, englishes, system):
    r = {"label": 0, "decision": 0, "tickets": 0, "dropped": 0, "junk_kept": 0, "to_human": 0, "notes": []}
    for row, english in zip(rows, englishes):
        got = system(english)
        expected = row["expected"]
        keep = got in ("support", "unsure")
        should_keep = expected == "support"
        r["tickets"] += should_keep
        r["label"] += got == expected
        r["decision"] += keep == should_keep
        r["to_human"] += got == "unsure"
        r["dropped"] += should_keep and not keep
        r["junk_kept"] += keep and not should_keep and got != "unsure"
        if got != expected:
            flag = "!!" if keep != should_keep and got != "unsure" else "  "
            note = textwrap.fill(english, width=100, initial_indent="      ", subsequent_indent="      ")
            r["notes"].append(f"{flag} #{row['id']} expected={expected} got={got}\n{note}")
    return r


def show(title, rows, results):
    n = len(rows)
    print(f"\n== {title}: {n} emails ==")
    headers = ("label", "keep/drop", "dropped", "junk kept", "to human")
    print(f"{'system':15}" + "".join(f"{h:>12}" for h in headers))
    for name, r in results:
        cells = (f"{r['label']}/{n}", f"{r['decision']}/{n}", f"{r['dropped']}/{r['tickets']}", r["junk_kept"], r["to_human"])
        print(f"{name:15}" + "".join(f"{c!s:>12}" for c in cells))
    if DETAILS:
        for name, r in results:
            print(f"\n-- {name}: mistakes --")
            print("\n".join(r["notes"]) or "  none")


def main():
    print(f"LLM providers: {llm.provider_order() or 'none'} | Ollama model: {env('OLLAMA_MODEL', 'qwen2.5:3b')}")
    try:
        classify_llm.classify("hello")
    except llm.LLMError as exc:
        sys.exit(f"No LLM answered ({exc}). Start Ollama or set a key in .env.")
    for title, name in SETS:
        rows = load(name)
        englishes = [to_english(r) for r in rows]
        results = [(label, score(rows, englishes, system)) for label, system in SYSTEMS]
        show(title, rows, results)
    if errors["llm"]:
        print(f"\nWarning: {errors['llm']} LLM calls failed and were counted as 'unsure'.")


main()