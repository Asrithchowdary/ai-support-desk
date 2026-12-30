import json
import sys
import textwrap
from pathlib import Path

from ai_support_desk import llm, nlp

sys.stdout.reconfigure(encoding="utf-8")  # Windows console fix

GOLDEN = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"


def show(title, text):
    print(f"  {title}:")
    print(textwrap.fill(text, width=100, initial_indent="    ", subsequent_indent="    "))


for line in GOLDEN.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    text = f"{row['subject']}. {row['body']}"
    lang, _ = nlp.detect_language(text)
    if lang == "en" or lang not in nlp.NLLB_CODES:
        continue
    print(f"\n#{row['id']} ({lang})")
    show("original", text)
    show("nllb", nlp.translate_with_nllb(text, lang))
    try:
        show("llm", llm.complete(nlp.TRANSLATE_SYSTEM, text))
    except llm.LLMError as exc:
        show("llm", f"(not available: {exc})")