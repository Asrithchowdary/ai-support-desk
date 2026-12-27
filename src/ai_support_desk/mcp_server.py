import logging
import os
from dataclasses import asdict

from mcp.server import MCPServer
from pydantic import BaseModel

from ai_support_desk.nlp import preprocess_email

# stdio rule: stdout is the protocol channel. Never print().
# Logging defaults to stderr, which is safe.
logging.basicConfig(level=logging.INFO)

mcp = MCPServer("ai-support-desk")

# Mock data for now. A real database comes in a later phase.
TICKETS = {
    "T-1001": {"customer": "alice@example.com", "subject": "Charged twice", "status": "open"},
    "T-1002": {"customer": "bob@example.com", "subject": "Cannot log in", "status": "closed"},
}
HISTORY = {
    "alice@example.com": ["2026-11-02: refund issued for order 8841", "2026-12-01: asked about invoice"],
}


class Classification(BaseModel):
    category: str
    confidence: float


@mcp.tool()
def classify_email(subject: str, body: str) -> Classification:
    """Classify a support email. Keyword placeholder; an LLM replaces it in Phase 5."""
    text = f"{subject} {body}".lower()
    rules = {
        "spam": ["winner", "free money", "click here"],
        "billing": ["charge", "refund", "invoice", "payment"],
        "technical": ["error", "crash", "bug", "login", "log in"],
    }
    for category, words in rules.items():
        if any(w in text for w in words):
            return Classification(category=category, confidence=0.6)
    return Classification(category="other", confidence=0.3)


@mcp.tool()
def process_email(subject: str, body: str) -> dict[str, str | float | bool]:
    """Detect the language, translate to English and decide whether to keep the email."""
    return asdict(preprocess_email(subject, body))


@mcp.tool()
def fetch_customer_history(email: str) -> list[str]:
    """Return past interactions for a customer email."""
    return HISTORY.get(email, [])

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host=os.getenv("MCP_HOST", "127.0.0.1"))