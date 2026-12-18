"""Read-only MCP server for explicitly scoped memory searches."""

from mcp.server.fastmcp import FastMCP

from agentproject.config import get_settings
from agentproject.memory.lifecycle import search_records

server = FastMCP("AgentProject memory")


@server.tool()
def search_archived_memory(query: str) -> list[dict]:
    """Search archived notes. Results may contain outdated facts."""
    return search_records(get_settings().database_path, query)


@server.tool()
def search_conversation(query: str, conversation_id: str) -> list[dict]:
    """Search original messages within one explicitly specified conversation."""
    if not conversation_id.strip():
        raise ValueError("A conversation ID is required")
    return search_records(get_settings().database_path, query, conversation_id)


if __name__ == "__main__":
    server.run(transport="stdio")
