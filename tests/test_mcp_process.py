import pytest
from mcp import Client

from ai_support_desk import mcp_server
from ai_support_desk.nlp import ProcessedEmail

pytestmark = pytest.mark.anyio


async def test_process_email_tool(monkeypatch):
    fake = ProcessedEmail("es", 0.99, "I was charged twice.", "billing or refund request", 0.9, True)
    monkeypatch.setattr(mcp_server, "preprocess_email", lambda subject, body: fake)
    async with Client(mcp_server.mcp) as client:
        result = await client.call_tool(
            "process_email",
            {"subject": "Doble cargo", "body": "Me cobraron dos veces."},
        )
    assert result.structured_content["keep"] is True