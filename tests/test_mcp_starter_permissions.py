from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentproject import mcp_bridge
from agentproject.config import Settings


class McpDiscoveryTests(IsolatedAsyncioTestCase):
    async def test_restricted_discovery_never_starts_stdio(self):
        stdio = {"name": "local", "transport": "stdio", "enabled": True}
        remote = {"name": "remote", "transport": "http", "enabled": True}
        settings = Settings(_env_file=None)
        tool = {"name": "example"}
        with (patch.object(mcp_bridge, "list_servers", return_value=[stdio, remote]),
              patch.object(mcp_bridge, "tools_for", AsyncMock(return_value=[tool])) as discovery):
            entries = await mcp_bridge.catalogue(settings, allow_stdio=False)
        discovery.assert_awaited_once_with(settings, remote)
        self.assertEqual(entries, [{"server": "remote", "transport": "http", "tool": tool}])
