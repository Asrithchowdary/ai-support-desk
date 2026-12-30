# AI Support Desk

Multilingual support-email triage. It reads an email in almost any language, translates it to English, and filters out spam and unrelated mail. Later phases add a drafted reply that a human approves.

## What works today
- Language detection (langdetect, about 55 languages) and translation to English (NLLB-200)
- Relevance filter: a zero-shot classifier, scored on a hand-labelled golden set
- FastAPI backend, Streamlit UI, and an MCP server (tools, a resource, a prompt) over stdio and Streamable HTTP
- Docker image, Docker Compose, and CI: ruff, pytest, an image build with a smoke test, and a push to GHCR

## Evaluation
The label wording was tuned on the first 25 golden emails (88% label accuracy) and then checked on 8 harder ones, where it dropped to 26/33 (79%). The decision that matters is keep or drop: 29/33 (88%) correct, with 1 of 17 real tickets wrongly dropped. Known misses: phishing disguised as support, sales pitches, and near-empty emails. These are targeted in the LLM, human-review and guardrail phases.

## Run it
```
uv sync
uv run pytest
uv run --group ml uvicorn ai_support_desk.api:app
uv run streamlit run src/ai_support_desk/ui.py
```
The `ml` group installs the model packages (several GB, downloaded on first use).

## Planned
LLM replies with few-shot prompts, LangGraph agents with human approval, retrieval, guardrails and MCP security, evals and tracing, Kubernetes, and cloud deployment.
