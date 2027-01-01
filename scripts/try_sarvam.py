import sys
import textwrap

import httpx

from ai_support_desk import sarvam
from ai_support_desk.settings import env

sys.stdout.reconfigure(encoding="utf-8")

SAMPLES = [
     ("hi", "मेरा ऑर्डर अभी तक नहीं आया है, कृपया मदद करें।"),
    ("te", "నా ఆర్డర్ ఇంకా రాలేదు, దయచేసి సహాయం చేయండి."),
    ("ta", "என் ஆர்டர் இன்னும் வரவில்லை, தயவுசெய்து உதவுங்கள்."),
]

if not env("SARVAM_API_KEY"):
    sys.exit("SARVAM_API_KEY is not set. Put it in .env (never in code).")

for lang, text in SAMPLES:
    print(f"\n[{lang}] {text}")
    try:
        result = sarvam.translate_to_english(text, lang)
    except httpx.HTTPStatusError as exc:
        print(f" HTTP {exc.response.status_code} (403 bad key, 402 text problem, 429 rate limit)")
    except sarvam.ERRORS as exc:
        print(f" failed: {type(exc).__name__}")
    else:
        print(textwrap.fill(result,width=100,initial_indent=" ->", subsequent_indent= "    "))