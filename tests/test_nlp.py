import pytest

from ai_support_desk import nlp


def test_english_skips_translation(monkeypatch):
    def boom():
        raise AssertionError("translator should not load for English")

    monkeypatch.setattr(nlp, "_translator", boom)
    assert nlp.translate_to_english("hello", "en") == "hello"


def test_unsupported_language_raises():
    with pytest.raises(ValueError):
        nlp.translate_to_english("xyz", "xx")


def test_spam_is_not_kept(monkeypatch):
    monkeypatch.setattr(nlp, "detect_language", lambda text: ("en", 0.99))
    monkeypatch.setattr(nlp, "classify_relevance", lambda text: ("spam or advertising", 0.9))
    assert nlp.preprocess_email("You won", "click here").keep is False


def test_support_request_is_kept(monkeypatch):
    monkeypatch.setattr(nlp, "detect_language", lambda text: ("en", 0.99))
    monkeypatch.setattr(nlp, "classify_relevance", lambda text: (nlp.SUPPORT_LABELS[0], 0.8))
    assert nlp.preprocess_email("Help", "cannot log in").keep is True

def test_detects_telugu():
    assert nlp.detect_language("నా ఆర్డర్ ఇంకా రాలేదు, దయచేసి సహాయం చేయండి.")[0] == "te"


def test_detects_english():
    assert nlp.detect_language("I was charged twice this month and need a refund.")[0] == "en"


def test_unreadable_language_goes_to_human(monkeypatch):
    monkeypatch.setattr(nlp, "detect_language", lambda text: ("unknown", 0.0))
    assert nlp.preprocess_email("???", "...").keep is True

def test_split_sentences_basic():
    assert nlp.split_sentences("I was charged twice. Please refund! Thanks?") == [
        "I was charged twice.",
        "Please refund!",
        "Thanks?",
    ]

def test_split_sentences_handles_hindi_danda():
    text = "मेरा ऑर्डर नहीं आया। कृपया मदद करें।"
    assert nlp.split_sentences(text) == ["मेरा ऑर्डर नहीं आया।", "कृपया मदद करें।"]