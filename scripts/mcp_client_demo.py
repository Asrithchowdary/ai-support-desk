import asyncio
import os

from mcp import Client

MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp")

async def main() -> None:
    async with Client(MCP_URL) as client:
        tools = await client.list_tools()
        print("tools:", [t.name for t in tools.tools])
        result = await client.call_tool(
            "classify_email",
            {"subject": "Double charge", "body": "I was charged twice"},
        )
        print("classify_email ->", result.structured_content)
asyncio.run(main())