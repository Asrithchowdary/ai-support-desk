import httpx

from ai_support_desk import llm, nlp, sarvam


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            request = httpx.Request("POST", sarvam.URL)
            response = httpx.Response(self.status, request=request)
            raise httpx.HTTPStatusError("error", request=request, response=response)

    def json(self):
        return self.payload


def test_available_needs_key_and_indian_language(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    assert sarvam.available("te") is False
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    assert sarvam.available("te") is True
    assert sarvam.available("es") is False


def test_translate_sends_the_expected_request(monkeypatch):
    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, json=json)
        return FakeResponse({"translated_text": "Hello"})

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.delenv("SARVAM_MODEL", raising=False)
    monkeypatch.setattr(httpx, "post", fake_post)
    assert sarvam.translate_to_english("నమస్తే.", "te") == "Hello"
    assert sent["url"] == "https://api.sarvam.ai/translate"
    assert sent["headers"] == {"api-subscription-key": "test-key"}
    assert sent["json"]["source_language_code"] == "te-IN"
    assert sent["json"]["target_language_code"] == "en-IN"
    assert sent["json"]["model"] == "sarvam-translate:v1"


def test_long_text_is_split_into_chunks():
    text = " ".join(["a" * 900 + "."] * 3)
    assert len(sarvam._chunks(text)) == 3


def test_nlp_prefers_sarvam_for_indian_languages(monkeypatch):
    def no_llm(system, user):
        raise AssertionError("the LLM should not run")

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(sarvam, "translate_to_english", lambda text, lang: "Order 55 has not arrived.")
    monkeypatch.setattr(llm, "complete", no_llm)
    assert nlp.translate("ఆర్డర్ 55 రాలేదు", "te") == ("Order 55 has not arrived.", "sarvam")


def test_nlp_falls_back_to_llm_when_sarvam_fails(monkeypatch):
    def broken(text, lang):
        raise sarvam.SarvamError("down")

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(sarvam, "translate_to_english", broken)
    monkeypatch.setattr(llm, "complete", lambda system, user: "Order 55 has not arrived.")
    assert nlp.translate("ఆర్డర్ 55 రాలేదు", "te") == ("Order 55 has not arrived.", "llm")


def test_nlp_falls_back_to_nllb_when_everything_fails(monkeypatch):
    def broken(text, lang):
        raise sarvam.SarvamError("down")

    def no_llm(system, user):
        raise llm.LLMError("down")

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(sarvam, "translate_to_english", broken)
    monkeypatch.setattr(llm, "complete", no_llm)
    monkeypatch.setattr(nlp, "translate_with_nllb", lambda text, lang: "NLLB TEXT")
    assert nlp.translate("ఆర్డర్ 55 రాలేదు", "te") == ("NLLB TEXT", "nllb")


def test_http_error_from_sarvam_is_handled(monkeypatch):
    def no_llm(system, user):
        raise llm.LLMError("down")

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(httpx, "post", lambda url, headers, json, timeout: FakeResponse({}, status=429))
    monkeypatch.setattr(llm, "complete", no_llm)
    monkeypatch.setattr(nlp, "translate_with_nllb", lambda text, lang: "NLLB TEXT")
    assert nlp.translate("ఆర్డర్ 55 రాలేదు", "te") == ("NLLB TEXT", "nllb")