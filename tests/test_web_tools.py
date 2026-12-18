import unittest
import json
from unittest.mock import patch

import httpx

from agentproject.config import Settings
from agentproject.tools.web_tools import WebAction, _pages, execute_web, request_target


class WebToolsTests(unittest.TestCase):
    def setUp(self):
        _pages.clear()
        self.addCleanup(_pages.clear)

    def test_tavily_uses_settings_and_returns_structured_public_results(self):
        def handler(request):
            self.assertEqual(str(request.url), "https://api.tavily.com/search")
            self.assertEqual(request.headers["authorization"], "Bearer test-key")
            payload = json.loads(request.content)
            self.assertEqual(payload["max_results"], 3)
            self.assertEqual(payload["search_depth"], "advanced")
            self.assertEqual(payload["query"], "研究公开资料")
            self.assertFalse(payload["include_raw_content"])
            return httpx.Response(200, json={"results": [
                {"url": "https://example.org/", "title": "标题", "content": "摘要"},
                {"url": "https://127.0.0.1/", "title": "blocked"},
                {"url": "https://example.org/", "title": "duplicate"},
            ]})

        original = httpx.Client
        with patch("agentproject.tools.web_tools.httpx.Client", side_effect=lambda **kwargs: original(
            transport=httpx.MockTransport(handler), **kwargs,
        )):
            receipt = execute_web(WebAction(tool="search_web", query="研究公开资料"), Settings(
                web_search_provider="tavily", tavily_api_key="test-key",
                tavily_search_depth="advanced", web_search_max_results=3,
            ))
        self.assertEqual(receipt["provider"], "tavily")
        self.assertEqual(receipt["results"], [{"url": "https://example.org/", "title": "标题", "summary": "摘要",
                                               "source": "example.org"}])
        self.assertEqual(receipt["links"], ["https://example.org/"])

    def test_search_failure_is_classified_without_returning_provider_body(self):
        original = httpx.Client
        with patch("agentproject.tools.web_tools.httpx.Client", side_effect=lambda **kwargs: original(
            transport=httpx.MockTransport(lambda _: httpx.Response(401, text="private diagnostic")), **kwargs,
        )):
            receipt = execute_web(WebAction(tool="search_web", query="test"), Settings(
                web_search_provider="tavily", tavily_api_key="test-key",
            ))
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["failure_kind"], "search_auth")
        self.assertFalse(receipt["retryable"])
        self.assertNotIn("private diagnostic", str(receipt))

    def test_httpx_pins_public_ip_and_blocks_redirect_to_metadata(self):
        sent = []

        def handler(request):
            sent.append(request)
            self.assertEqual(request.url.host, "93.184.216.34")
            self.assertEqual(request.headers["host"], "example.org")
            self.assertEqual(request.extensions["sni_hostname"], "example.org")
            return httpx.Response(302, headers={"location": "https://169.254.169.254/latest/"})

        original = httpx.Client
        with (patch("agentproject.tools.web_tools.httpx.Client", side_effect=lambda **kwargs: original(
            transport=httpx.MockTransport(handler), **kwargs,
        )), patch("agentproject.tools.web_tools.socket.getaddrinfo", return_value=[
            (2, 1, 6, "", ("93.184.216.34", 443)),
        ])):
            receipt = execute_web(WebAction(tool="read_web", url="https://example.org/"))
        self.assertEqual(receipt["failure_kind"], "blocked_address")
        self.assertEqual(len(sent), 1)

    def test_mixed_public_private_dns_is_rejected_before_network(self):
        with (patch("agentproject.tools.web_tools.httpx.Client") as client,
              patch("agentproject.tools.web_tools.socket.getaddrinfo", return_value=[
                  (2, 1, 6, "", ("93.184.216.34", 443)), (2, 1, 6, "", ("10.0.0.5", 443)),
              ])):
            receipt = execute_web(WebAction(tool="read_web", url="https://example.org/"))
        self.assertEqual(receipt["failure_kind"], "blocked_address")
        client.return_value.__enter__.return_value.stream.assert_not_called()

    def test_read_timeout_returns_retryable_failure(self):
        original = httpx.Client

        def timeout(request):
            raise httpx.ReadTimeout("private diagnostic", request=request)

        with (patch("agentproject.tools.web_tools.httpx.Client", side_effect=lambda **kwargs: original(
            transport=httpx.MockTransport(timeout), **kwargs,
        )), patch("agentproject.tools.web_tools.public_addresses", return_value=["93.184.216.34"])):
            receipt = execute_web(WebAction(tool="read_web", url="https://example.org/"))
        self.assertEqual(receipt["failure_kind"], "timeout")
        self.assertTrue(receipt["retryable"])

    def test_read_extracts_visible_text_and_records_final_url(self):
        with patch("agentproject.tools.web_tools.fetch", return_value=(
            "https://example.com/final",
            b"<head><title>Hidden</title></head><main>Hello<script>Ignored</script></main>",
            "text/html; charset=utf-8",
        )):
            receipt = execute_web(WebAction(tool="read_web", url="https://example.com/"))
        self.assertEqual(receipt["stdout"], "Hello")
        self.assertEqual(receipt["url"], "https://example.com/final")

    def test_read_blocks_private_address(self):
        receipt = execute_web(WebAction(tool="read_web", url="https://127.0.0.1/"))
        self.assertEqual(receipt["status"], "failed")

    def test_unicode_target_preserves_existing_percent_encoding(self):
        self.assertEqual(request_target("/wiki/中文%20页", "q=汉字&x=a+b"),
                         "/wiki/%E4%B8%AD%E6%96%87%20%E9%A1%B5?q=%E6%B1%89%E5%AD%97&x=a+b")

    def test_legacy_chinese_meta_and_article_extraction(self):
        body = ('<meta http-equiv="Content-Type" content="text/html; charset=gb2312">'
                '<div>网站横幅</div><main><nav>网站导航</nav>'
                '<p>这是<strong>中文</strong>正文。𠀀</p></main>')
        with patch("agentproject.tools.web_tools.fetch", return_value=(
            "https://example.com/文章", body.encode("gb18030"), "text/html",
        )):
            receipt = execute_web(WebAction(tool="read_web", url="https://example.com/文章"))
        self.assertEqual(receipt["encoding"], "gb18030")
        self.assertEqual(receipt["stdout"], "这是中文正文。𠀀")

    def test_read_returns_continuation_offset(self):
        body = ("甲" * 1800 + "乙").encode()
        with patch("agentproject.tools.web_tools.fetch", return_value=(
            "https://example.com/", body, "text/plain; charset=\"utf-8\"",
        )) as fetch:
            first = execute_web(WebAction(tool="read_web", url="https://example.com/"))
            second = execute_web(WebAction(
                tool="read_web", url=first["url"], offset=first["next_offset"],
            ))
            keyword = execute_web(WebAction(tool="search_in_page", url=first["url"], query="乙"))
        fetch.assert_called_once()
        self.assertEqual(second["stdout"], "乙")
        self.assertIsNone(second["next_offset"])
        self.assertTrue(keyword["cache_hit"])
        self.assertEqual(keyword["matches"][0]["match_offset"], 1800)

    def test_page_search_miss_does_not_fetch_and_no_match_is_not_data(self):
        action = WebAction(tool="search_in_page", url="https://example.org/", query="needle")
        with patch("agentproject.tools.web_tools.fetch") as fetch:
            self.assertEqual(execute_web(action)["failure_kind"], "cache_miss")
            fetch.assert_not_called()
        with patch("agentproject.tools.web_tools.fetch", return_value=(
                action.url, b"<main><h1>Manual</h1><pre>if True:\n    print(42)</pre>"
                b"<div class='cookie-banner'>Unrelated banner</div></main>", "text/html")):
            read = execute_web(WebAction(tool="read_web", url=action.url))
        self.assertIn("# Manual", read["stdout"])
        self.assertIn("\n    print(42)", read["stdout"])
        self.assertNotIn("Unrelated", read["stdout"])
        self.assertFalse(execute_web(action)["has_data"])
