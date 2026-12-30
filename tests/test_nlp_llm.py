from ai_support_desk import llm, nlp


def test_numbers_preserved():
    assert nlp.numbers_preserved("Pedido 8841 por $5,000", "Order 8841 for $5,000")
    assert not nlp.numbers_preserved("Pedido 8841", "Order number missing")


def test_translate_uses_llm_when_numbers_survive(monkeypatch):
    def no_nllb(text, lang):
        raise AssertionError("NLLB should not run")

    monkeypatch.setattr(llm, "complete", lambda system, user: "Please refund order 8841.")
    monkeypatch.setattr(nlp, "translate_with_nllb", no_nllb)
    assert nlp.translate("Reembolse el pedido 8841.", "es") == ("Please refund order 8841.", "llm")


def test_translate_falls_back_when_llm_loses_a_number(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda system, user: "Please refund my order.")
    monkeypatch.setattr(nlp, "translate_with_nllb", lambda text, lang: "NLLB TEXT")
    assert nlp.translate("Reembolse el pedido 8841.", "es") == ("NLLB TEXT", "nllb")


def test_translate_falls_back_when_llm_is_down(monkeypatch):
    def down(system, user):
        raise llm.LLMError("down")

    monkeypatch.setattr(llm, "complete", down)
    monkeypatch.setattr(nlp, "translate_with_nllb", lambda text, lang: "NLLB TEXT")
    assert nlp.translate("Hola.", "es") == ("NLLB TEXT", "nllb")


def test_summary_is_empty_without_an_llm():
    assert nlp.summarize("I was charged twice.") == ""