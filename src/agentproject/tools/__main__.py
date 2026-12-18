"""Start the read-only MCP server via python -m agentproject.tools."""

from agentproject.tools.mcp_server import server


if __name__ == "__main__":
    server.run(transport="stdio")
