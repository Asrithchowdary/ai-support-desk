import pytest
from mcp import Client

from ai_support_desk.mcp_server import HISTORY, mcp

pytestmark = pytest.mark.anyio


async def test_lists_tools():
    async with Client(mcp) as client:
        result = await client.list_tools()
    names = {t.name for t in result.tools}
    assert {"classify_email", "fetch_customer_history"} <= names


async def test_classify_billing():
    async with Client(mcp) as client:
        result = await client.call_tool(
            "classify_email",
            {"subject": "Double charge", "body": "I was charged twice"},
        )
    assert result.structured_content["category"] == "billing"


def test_customer_history_entries_are_separate():
    assert len(HISTORY["alice@example.com"]) == 2