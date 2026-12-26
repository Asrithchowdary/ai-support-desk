import json
import logging
import os

from mcp.server import MCPServer
from mcp.server.mcpserver import Message, UserMessage
from pydantic import BaseModel

#Logging defaults to stderr, which is safe.
#sdio rule: stdout is the protocol channel. Never print()

logging.basicConfig(level=logging.INFO)

mcp = MCPServer("ai-support-desk")


#Mock data for now. A real database comes in a later phase.
TICKETS = {
    "T-1001": {"customer": "alice@example.com", "subject": "Charged twice", "status": "open"},
    "T-1002": {"customer": "bob@example.com", "subject": "Cannot login", "status": "closed"},
}

HISTORY = {
        "alice@example.com": ["2026-11-02: refund issued for order 8841", "2026-12-01: asked about invoice"],
}

class Classification(BaseModel):
    category: str
    confidence: float

@mcp.tool()
def classify_email(subject: str, body: str) -> Classification:
    """Classify a support email. Keyword placeholder; an LLM replaces it in Phase 3."""
    text = f"{subject} {body}".lower()
    rules= {
        "spam": ["winner", "free money", "click here"],
        "billing": ["charge", "refund", "invoice", "payment"],
        "technical": ["error", "crash", "bug", "login", "log in"],
    }
    for category, words in rules.items():
        if any(w in text for w in words):
          return Classification(category=category, confidence=0.6)
    return Classification(category="others", confidence=0.3)    

@mcp.tool()
def fetch_customer_history(email: str) -> list[str]:
    """Return past interactions for a customer email."""
    return HISTORY.get(email, [])

@mcp.resource("ticket://{ticket_id}")
def get_ticket(ticket_id: str) -> str:
    """Read one support ticket as JSON."""
    ticket = TICKETS.get(ticket_id)
    if ticket is None:
        raise ValueError(f"Unknown ticket: {ticket_id}")
    return json.dumps(ticket)

@mcp.prompt(title= "Draft reply")
def draft_reply(customer_name: str, category: str, email_body: str) -> list[Message]:
    """Template for drafting a support reply."""
    return [
        UserMessage(
            f"YOU are a support agent. Write a short, polite reply to {customer_name}. "
            f"The email was classified as '{category}'.\n\nEmail:\n{email_body}"
        )
    ]

if __name__ == "__main__":
    mcp.run(transport="streamable-http",host=os.getenv("MCP_HOST","127.0.0.1"))