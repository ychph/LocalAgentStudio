import asyncio
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx

from agentproject import mcp_bridge
from agentproject.config import Settings
from agentproject.runtime.agent_loop import context, receipt_signature
from agentproject.runtime.audit import redact
from agentproject.runtime.llm import complete, complete_tools
from agentproject.runtime.vision import feedback_messages

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aN1cAAAAASUVORK5CYII=')


def result(data=PNG, mime="image/png"):
    return SimpleNamespace(content=[SimpleNamespace(type="image", mimeType=mime,
                                                    data=base64.b64encode(data).decode())])


class ImageStorageTests(TestCase):
    def test_validation_limits_and_no_writes_for_invalid_content(self):
        with TemporaryDirectory() as folder:
            settings = Settings(_env_file=None, database_path=Path(folder) / 'a.sqlite3')
            for invalid in (result(b'not png'), result(mime='image/svg+xml'), result(PNG + b'x' * (4*1024*1024))):
                with self.assertRaises(mcp_bridge.McpError):
                    mcp_bridge.store_images(settings, invalid)
            bad = result()
            bad.content[0].data = 'not base64!'
            with self.assertRaises(mcp_bridge.McpError):
                mcp_bridge.store_images(settings, bad)
            self.assertFalse((Path(folder) / 'mcp-images').exists())

    def test_latest_only_text_fallback_and_missing_image(self):
        with TemporaryDirectory() as folder:
            settings = Settings(_env_file=None, database_path=Path(folder) / 'a.sqlite3')
            images = mcp_bridge.store_images(settings, result())
            row = {'status':'ok', 'id':2, 'tool':'mcp__blender__look', 'images':images}
            self.assertIsInstance(feedback_messages(settings, [row])[0]['content'], str)
            settings.model_vision_enabled = True
            messages = feedback_messages(settings, [{**row, 'id':1}, row])
            self.assertEqual(len(messages), 1)
            self.assertEqual(len(messages[0]['content']), 2)
            self.assertIn('#2', messages[0]['content'][0]['text'])
            self.assertNotEqual(receipt_signature(row), receipt_signature({**row, 'images':[]}))
            self.assertNotIn(base64.b64encode(PNG).decode(), json.dumps(redact(messages, '')))
            self.assertNotIn('image_url', json.dumps(feedback_messages(settings, [{**row, 'images':[{'id':'../outside'}]}])))
            (Path(folder) / 'mcp-images' / images[0]['id']).unlink()
            self.assertIsInstance(feedback_messages(settings, [row])[0]['content'], str)


class ImageRequestTests(IsolatedAsyncioTestCase):
    async def test_mcp_capture_reaches_structured_and_native_requests(self):
        with TemporaryDirectory() as folder:
            settings = Settings(_env_file=None, database_path=Path(folder) / 'a.sqlite3',
                                model_vision_enabled=True, structured_output=False, log_enabled=False)
            mcp_bridge.add_server(settings, 'blender', 'stdio', command='fake')
            async def listed(*args):
                return [{'name':'look'}]
            async def captured(*args):
                return result()
            with patch.object(mcp_bridge, 'tools_for', listed), patch.object(mcp_bridge, '_call', captured):
                row = await mcp_bridge.call_tool(settings, 'blender', 'look', {})
            self.assertTrue(row['has_data'])
            row.update(id=1, tool='mcp__blender__look')
            original = httpx.AsyncClient
            payloads = []
            def respond(request):
                payloads.append(json.loads(request.content))
                return httpx.Response(200, json={'choices':[{'message':{'role':'assistant','content':'ok'}}]})
            state = {'settings':settings,'query':'Check the picture','history':[],'candidates':[], 'receipts':[row]}
            with patch('agentproject.runtime.llm.httpx.AsyncClient', lambda **kw: original(
                    transport=httpx.MockTransport(respond), **kw)):
                for native in (False, True):
                    messages, exchanges = context(state, native)
                    self.assertNotIn('base64', json.dumps(exchanges))
                    if native:
                        await complete_tools(messages, settings, [])
                    else:
                        await complete(messages, settings, schema={})
            for payload in payloads:
                image = next(m for m in payload['messages'] if isinstance(m['content'], list))
                url = image['content'][1]['image_url']['url']
                self.assertEqual(base64.b64decode(url.split(',',1)[1]), PNG)
