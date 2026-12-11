from dataclasses import dataclass
from functools import lru_cache

LANG_MODEL = "papluca/xlm-roberta-base-language-detection"
TRANSLATE_MODEL = "facebook/nllb-200-distilled-600M"
ZEROSHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"

# Language codes the detector outputs -> NLLB (FLORES-200) codes
NLLB_CODES = {
    "ar": "arb_Arab", "bg": "bul_Cyrl", "de": "deu_Latn", "el": "ell_Grek",
    "es": "spa_Latn", "fr": "fra_Latn", "hi": "hin_Deva", "it": "ita_Latn",
    "ja": "jpn_Jpan", "nl": "nld_Latn", "pl": "pol_Latn", "pt": "por_Latn",
    "ru": "rus_Cyrl", "sw": "swh_Latn", "th": "tha_Thai", "tr": "tur_Latn",
    "ur": "urd_Arab", "vi": "vie_Latn", "zh": "zho_Hans",
}

SUPPORT_LABEL = "customer support request"
LABELS = [SUPPORT_LABEL, "spam or advertising", "unrelated to customer support"]


# Lazy loaders: models download and load on first use, not at import time.
# (Like a Spring @Lazy singleton bean.)
@lru_cache
def _lang_detector():
    from transformers import pipeline

    return pipeline("text-classification", model=LANG_MODEL)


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
    result = _lang_detector()(text, truncation=True, max_length=512)[0]
    return result["label"], float(result["score"])


def translate_to_english(text: str, lang: str) -> str:
    if lang == "en":
        return text
    src = NLLB_CODES.get(lang)
    if src is None:
        raise ValueError(f"Unsupported language: {lang}")
    import torch

    tokenizer, model = _translator()
    tokenizer.src_lang = src
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=400)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
            max_new_tokens=400,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0]


def classify_relevance(text: str) -> tuple[str, float]:
    out = _zeroshot()(text[:1500], candidate_labels=LABELS)
    return out["labels"][0], float(out["scores"][0])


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
    english = translate_to_english(text, lang)
    label, score = classify_relevance(english)
    return ProcessedEmail(lang, lang_score, english, label, score, keep=(label == SUPPORT_LABEL))

def zero_shot_top(text: str, labels: list[str], template: str | None = None) -> tuple[str, float]:
    kwargs ={"candidate_labels":labels}
    if template:
        kwargs["hypothesis_template"] = template
    out = _zeroshot()(text[:1500], **kwargs)
    return out["labels"][0],float(out["scores"][0])