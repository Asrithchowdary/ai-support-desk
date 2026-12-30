import os

import pytest

from ai_support_desk import nlp

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_ML_TESTS") != "1",
    reason="needs the real models; run with RUN_ML_TESTS=1 and --group ml",
)


def test_spanish_refund_is_kept():
    result = nlp.preprocess_email("Doble cargo", "Hola, me cobraron dos veces este mes. Necesito un reembolso.")
    assert result.language == "es"
    assert result.keep is True
    assert result.translator == "nllb"


def test_long_email_keeps_its_last_sentence():
    text = "Me cobraron dos veces este mes. " * 60 + "Por favor cancelen mi cuenta."
    assert "cancel" in nlp.translate_with_nllb(text, "es").lower()


def test_short_email_keeps_the_refund_sentence():
    english = nlp.translate_with_nllb(
        "Doble cargo. Hola, me cobraron dos veces este mes. Necesito un reembolso.", "es"
    )
    assert any(word in english.lower() for word in ("refund", "reimburs"))


def test_telugu_order_is_kept():
    result = nlp.preprocess_email("ఆర్డర్", "నా ఆర్డర్ ఇంకా రాలేదు, దయచేసి సహాయం చేయండి.")
    assert result.language == "te"
    assert result.keep is True


def test_llm_translation_when_ollama_is_running(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "ollama")
    english, translator = nlp.translate("Hola, me cobraron dos veces este mes. Necesito un reembolso.", "es")
    if translator != "llm":
        pytest.skip("Ollama is not running, or the model is not installed")
    assert any(word in english.lower() for word in ("refund", "reimburs"))