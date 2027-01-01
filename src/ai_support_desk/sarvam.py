import re

import httpx

from ai_support_desk.settings import env

URL = "https://api.sarvam.ai/translate"
MAX_CHARS = 1800  # the API accepts 2,000 characters per request; stay under it

# langdetect code -> Sarvam code
SARVAM_CODES = {
    "bn": "bn-IN", "gu": "gu-IN", "hi": "hi-IN", "kn": "kn-IN", "ml": "ml-IN", "mr": "mr-IN",
    "ne": "ne-IN", "pa": "pa-IN", "ta": "ta-IN", "te": "te-IN", "ur": "ur-IN",
}


class SarvamError(Exception):
    """Sarvam could not translate this text."""


# Failures we expect: network or HTTP errors (bad key, no credit, rate limit),
# or a reply in an unexpected shape. Anything else is a bug and should surface.
ERRORS = (httpx.HTTPError, SarvamError, KeyError, ValueError, TypeError)


def available(lang: str) -> bool:
    return bool(env("SARVAM_API_KEY")) and lang in SARVAM_CODES


def _chunks(text: str) -> list[str]:
    # Same sentence rule as nlp.split_sentences, kept here to avoid a circular import.
    sentences = [s for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s]
    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > MAX_CHARS:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def translate_to_english(text: str, lang: str) -> str:
    key = env("SARVAM_API_KEY")
    source = SARVAM_CODES.get(lang)
    if not key or source is None:
        raise SarvamError("Sarvam is not configured for this language")
    parts = []
    for chunk in _chunks(text):
        r = httpx.post(
            URL,
            headers={"api-subscription-key": key},
            json={
                "input": chunk,
                "source_language_code": source,
                "target_language_code": "en-IN",
                "model": env("SARVAM_MODEL", "sarvam-translate:v1"),
            },
            timeout=30,
        )
        r.raise_for_status()
        parts.append(r.json()["translated_text"])
    return " ".join(parts)