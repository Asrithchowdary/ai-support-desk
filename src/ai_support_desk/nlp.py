import re
from dataclasses import dataclass
from functools import lru_cache

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # langdetect is random by default; this makes it repeatable

TRANSLATE_MODEL = "facebook/nllb-200-distilled-600M"
ZEROSHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
SHORT_EMAIL_TOKENS = 120  # up to this size an email is translated in one piece

# langdetect code -> NLLB (FLORES-200) code
NLLB_CODES = {
    "ar": "arb_Arab", "bg": "bul_Cyrl", "bn": "ben_Beng", "cs": "ces_Latn",
    "de": "deu_Latn", "el": "ell_Grek", "es": "spa_Latn", "fa": "pes_Arab",
    "fr": "fra_Latn", "gu": "guj_Gujr", "he": "heb_Hebr", "hi": "hin_Deva",
    "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "kn": "kan_Knda",
    "ko": "kor_Hang", "ml": "mal_Mlym", "mr": "mar_Deva", "ne": "npi_Deva",
    "nl": "nld_Latn", "pa": "pan_Guru", "pl": "pol_Latn", "pt": "por_Latn",
    "ro": "ron_Latn", "ru": "rus_Cyrl", "sv": "swe_Latn", "sw": "swh_Latn",
    "ta": "tam_Taml", "te": "tel_Telu", "th": "tha_Thai", "tr": "tur_Latn",
    "uk": "ukr_Cyrl", "ur": "urd_Arab", "vi": "vie_Latn",
    "zh-cn": "zho_Hans", "zh-tw": "zho_Hant",
}

SUPPORT_LABELS = ("billing or refund request", "login or technical problem", "order or delivery problem")
LABELS = [*SUPPORT_LABELS, "spam or scam", "personal or unrelated message"]


# Lazy loaders: models download and load on first use, not at import time.
@lru_cache
def _translator():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TRANSLATE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATE_MODEL)
    return tokenizer, model


@lru_cache
def _zeroshot():
    from transformers import pipeline

    return pipeline("zero-shot-classification", model=ZEROSHOT_MODEL)


def detect_language(text: str) -> tuple[str, float]:
    try:
        best = detect_langs(text)[0]
    except LangDetectException:  # empty text or only symbols
        return "unknown", 0.0
    return best.lang, best.prob


def split_sentences(text: str) -> list[str]:
    # Splits after . ! ? and the Hindi danda when whitespace follows
    return [s for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s]


def translate_to_english(text: str, lang: str) -> str:
    if lang == "en" or not text.strip():
        return text
    src = NLLB_CODES.get(lang)
    if src is None:
        raise ValueError(f"Unsupported language: {lang}")
    import torch

    tokenizer, model = _translator()
    tokenizer.src_lang = src
    if tokenizer.convert_tokens_to_ids(src) == tokenizer.unk_token_id:
        raise ValueError(f"NLLB does not know language code {src}")
    # Short emails go in whole so the model keeps the context between sentences.
    # Long ones are split so nothing is cut off at the token limit.
    if len(tokenizer.tokenize(text)) <= SHORT_EMAIL_TOKENS:
        pieces = [text.strip()]
    else:
        pieces = split_sentences(text)
    inputs = tokenizer(pieces, return_tensors="pt", padding=True, truncation=True, max_length=200)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
            max_new_tokens=200,
            num_beams=4,
        )
    return " ".join(tokenizer.batch_decode(out, skip_special_tokens=True))


def zero_shot_top(text: str, labels: list[str], template: str | None = None) -> tuple[str, float]:
    kwargs = {"candidate_labels": labels}
    if template:
        kwargs["hypothesis_template"] = template
    out = _zeroshot()(text[:1500], **kwargs)
    return out["labels"][0], float(out["scores"][0])


def classify_relevance(text: str) -> tuple[str, float]:
    return zero_shot_top(text, LABELS)


@dataclass
class ProcessedEmail:
    language: str
    language_score: float
    english_text: str
    label: str
    label_score: float
    keep: bool


def preprocess_email(subject: str, body: str) -> ProcessedEmail:
    text = f"{subject}. {body}".strip()
    lang, lang_score = detect_language(text)
    try:
        english = translate_to_english(text, lang)
    except ValueError:  # unreadable language: never drop it, a human should look
        return ProcessedEmail(lang, lang_score, text, "needs human review", 0.0, keep=True)
    label, score = classify_relevance(english)
    return ProcessedEmail(lang, lang_score, english, label, score, keep=(label in SUPPORT_LABELS))