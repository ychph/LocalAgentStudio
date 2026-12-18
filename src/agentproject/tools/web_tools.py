"""Search public sources and extract text from public HTTPS pages."""

import codecs
from collections import OrderedDict
from dataclasses import dataclass
from ipaddress import ip_address
import re
import socket
from threading import Lock
from time import monotonic
from typing import Literal
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup, ParserRejectedMarkup
from pydantic import BaseModel, ConfigDict, Field
from trafilatura import extract

from agentproject.config import Settings, get_settings
from agentproject.tools.excerpts import PAGE_SIZE, excerpts, page


class WebAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: Literal["search_web", "read_web", "search_in_page"]
    query: str = Field(default="", max_length=300)
    url: str = Field(default="", max_length=1800)
    offset: int = Field(default=0, ge=0, le=600_000)
    limit: int | None = Field(default=None, ge=1, le=10)


_CHARSET = re.compile(r"""charset\s*=\s*["']?([\w.-]+)""", re.I)


def request_target(path: str, query: str) -> str:
    target = quote(path or "/", safe="/%:@!$&'()*+,;=-._~")
    if query:
        target += "?" + quote(query, safe="/%?:@!$&'()*+,;=-._~")
    return target


def decode_page(data: bytes, media: str) -> tuple[str, str]:
    for bom, encoding in (
        (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
        (codecs.BOM_UTF8, "utf-8-sig"),
    ):
        if data.startswith(bom):
            return data.decode(encoding, errors="replace"), encoding
    declared = _CHARSET.search(media)
    meta = None
    if "html" in media:
        head = data[:4096].decode("ascii", errors="ignore")
        for tag in re.findall(r"<meta\b[^>]*>", head, flags=re.I):
            meta = _CHARSET.search(tag)
            if meta:
                break
    for label in [item[1] for item in (declared, meta) if item] + ["utf-8", "gb18030", "big5"]:
        name = label.lower()
        if name in {"gbk", "gb2312", "gb_2312-80", "x-gbk"}:
            name = "gb18030"
        try:
            return data.decode(name), name
        except (UnicodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace"), "utf-8"


MAX_BYTES = 600_000
TAVILY_URL = "https://api.tavily.com/search"
REDIRECTS = {301, 302, 303, 307, 308}
BLOCKS = ("p", "div", "section", "article", "main", "li", "tr", "blockquote",
          "pre", "h1", "h2", "h3", "h4", "h5", "h6")


class WebError(ValueError):
    def __init__(self, message: str, kind: str, retryable: bool = False):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


def public_ip(value: str) -> bool:
    address = ip_address(value)
    return (address.is_global and not address.is_multicast and not address.is_reserved
            and not getattr(address, "ipv4_mapped", None)
            and not getattr(address, "sixtofour", None)
            and not getattr(address, "teredo", None)
            and value != "168.63.129.16")


def parse_public_url(url: str):
    parsed = urlsplit(url)
    if (len(url) > 1800 or parsed.scheme != "https" or not parsed.hostname
            or parsed.username is not None or parsed.port not in (None, 443)
            or "\\" in url or any(ord(c) < 32 or ord(c) == 127 for c in url)):
        raise WebError("仅支持公开、无登录信息的 HTTPS 网页。", "invalid_url")
    host = parsed.hostname.rstrip(".").encode("idna").decode("ascii")
    if not host or "%" in host or host == "localhost" or host.endswith(
        (".localhost", ".local", ".internal", ".home.arpa"),
    ):
        raise WebError("禁止访问本机或内网地址。", "blocked_address")
    try:
        literal = ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and not public_ip(host):
        raise WebError("禁止访问本机或内网地址。", "blocked_address")
    return parsed, host


def public_addresses(host: str) -> list[str]:
    try:
        addresses = list(dict.fromkeys(
            entry[4][0] for entry in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        ))
    except OSError as exc:
        raise WebError("无法解析网页域名。", "dns", True) from exc
    if not addresses or any(not public_ip(address) for address in addresses):
        raise WebError("域名解析到了非公网地址，已阻止访问。", "blocked_address")
    return addresses


def fetch(url: str, timeout: float = 10) -> tuple[str, bytes, str]:
    deadline = monotonic() + timeout
    # Disable proxy environment and connection reuse: each request uses a checked IP
    # and the original Host/TLS identity, even across redirects with a shared IP.
    with httpx.Client(trust_env=False, follow_redirects=False,
                      limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for _ in range(4):
            parsed, host = parse_public_url(url)
            host_header = f"[{host}]" if ":" in host else host
            for address in public_addresses(host)[:4]:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise WebError("读取网页超时。", "timeout", True)
                ip = f"[{address}]" if ":" in address else address
                target = request_target(parsed.path, parsed.query)
                try:
                    with client.stream(
                        "GET", f"https://{ip}{target}", timeout=min(remaining, 5),
                        headers={"Host": host_header, "User-Agent": "AgentProject/13",
                                 "Accept-Encoding": "identity", "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
                        extensions={"sni_hostname": host},
                    ) as response:
                        if response.status_code in REDIRECTS:
                            location = response.headers.get("location")
                            if not location:
                                raise WebError("网页重定向缺少目标地址。", "http")
                            url = urljoin(url, location)
                            break
                        if response.status_code != 200:
                            code = response.status_code
                            raise WebError(f"网站返回 HTTP {code}。", "http", code == 429 or code >= 500)
                        media = response.headers.get("content-type", "").lower()
                        if media.split(";", 1)[0].strip() not in {
                            "text/html", "text/plain", "text/xml", "application/xml", "application/xhtml+xml",
                            "application/rss+xml",
                        }:
                            raise WebError("页面没有可读取的 HTML 或文本。", "content_type")
                        if response.headers.get("content-encoding", "identity").lower() != "identity":
                            raise WebError("网页使用了不受支持的传输编码。", "content_type")
                        body = bytearray()
                        for chunk in response.iter_raw(chunk_size=16384):
                            if monotonic() >= deadline:
                                raise WebError("读取网页超时。", "timeout", True)
                            body.extend(chunk[:MAX_BYTES - len(body)])
                            if len(body) >= MAX_BYTES:
                                break
                        return url, bytes(body), media
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    continue
            else:
                raise WebError("无法建立网页 HTTPS 连接。", "connection", True)
        raise WebError("网页重定向次数过多。", "redirect")


def html_text(body: str) -> tuple[str, str]:
    soup = BeautifulSoup(body, "html.parser")
    title = " ".join(soup.title.stripped_strings)[:200] if soup.title else ""
    for tag in soup.select("script, style, noscript, svg, head, nav, footer, aside, template, "
                           "form, iframe, [hidden], [aria-hidden='true'], [role='navigation'], "
                           ".sidebar, .ad, .advertisement, .cookie-banner, [role='complementary']"):
        tag.decompose()
    semantic = soup.find("main") or soup.find("article") or soup.find(attrs={"role": "main"})
    if semantic is None:
        extracted = extract(str(soup), output_format="markdown", fast=True,
                            favor_precision=True, include_comments=False, include_tables=True)
        if extracted:
            return title, extracted.strip()
    content = semantic or soup.body or soup
    if not content.get_text(strip=True):
        content = soup.body or soup
    code_blocks = []
    for tag in content.find_all("pre"):
        token = f"\ue000{len(code_blocks)}\ue001"
        raw = tag.get_text().strip("\n")
        fence = "`" * max(3, max((len(m) + 1 for m in re.findall(r"`+", raw)), default=3))
        code_blocks.append(f"{fence}\n{raw}\n{fence}")
        tag.replace_with(f"\n{token}\n")
    for tag in content.find_all(("h1", "h2", "h3", "h4", "h5", "h6", "li")):
        tag.insert(0, "- " if tag.name == "li" else "#" * int(tag.name[1]) + " ")
    for br in content.find_all("br"):
        br.replace_with("\n")
    for tag in content.find_all(BLOCKS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    for cell in content.find_all(("td", "th")):
        cell.insert_after(" | ")
    lines = [re.sub(r"\s+", " ", line).strip().removesuffix(" |")
             for line in content.get_text().splitlines()]
    cleaned = []
    seen = set()
    for line in lines:
        token = re.fullmatch(r"\ue000(\d+)\ue001", line)
        if token and len(token[1]) <= 5 and int(token[1]) < len(code_blocks):
            cleaned.append(code_blocks[int(token[1])])
        elif line and (len(line) < 45 or line not in seen):
            cleaned.append(line)
            seen.add(line)
    return title, "\n".join(cleaned)


@dataclass(frozen=True)
class CachedPage:
    url: str
    title: str
    body: str
    encoding: str
    download_truncated: bool
    expires: float


_pages: OrderedDict[str, CachedPage] = OrderedDict()
_page_lock = Lock()


def get_page(url: str, timeout: float, *, cached_only: bool) -> tuple[CachedPage, bool]:
    parsed, _ = parse_public_url(url)
    key = parsed._replace(fragment="").geturl()
    with _page_lock:
        entry = _pages.get(key)
        if entry and entry.expires > monotonic():
            _pages.move_to_end(key)
            return entry, True
    if cached_only:
        raise WebError("网页缓存不存在或已过期；先用 read_web 读取。", "cache_miss")
    final, data, media = fetch(key, timeout)
    text, encoding = decode_page(data, media)
    title, text = html_text(text) if "html" in media else ("", text)
    text = "".join(c for c in text if c in "\n\t" or c.isprintable()).strip()[:600_000]
    if not text:
        raise WebError("网页没有可提取的正文。", "no_content")
    entry = CachedPage(final, title, text, encoding, len(data) >= MAX_BYTES, monotonic() + 300)
    with _page_lock:
        for address in (key, urlsplit(final)._replace(fragment="").geturl()):
            _pages[address] = entry
            _pages.move_to_end(address)
        while len(_pages) > 16:
            _pages.popitem(last=False)
    return entry, False


def search_tavily(query: str, settings: Settings) -> list[dict]:
    key = settings.tavily_api_key.get_secret_value()
    if not key:
        raise WebError("未配置 Tavily API Key。", "search_config")
    with httpx.Client(timeout=settings.web_timeout_seconds, follow_redirects=False,
                      trust_env=False) as client:
        response = client.post(TAVILY_URL, headers={"Authorization": f"Bearer {key}"}, json={
            "query": query, "search_depth": settings.tavily_search_depth,
            "topic": settings.tavily_topic, "max_results": settings.web_search_max_results,
            "include_answer": False, "include_raw_content": False,
        })
    code = response.status_code
    if code != 200:
        if code in {401, 403}:
            raise WebError("Tavily 拒绝认证，请检查配置。", "search_auth")
        if code in {429, 432, 433}:
            raise WebError(f"Tavily 暂不可用（HTTP {code}），请检查额度或速率限制。", "search_limit", code == 429)
        raise WebError(f"Tavily 返回 HTTP {code}。", "search_http", code >= 500)
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise WebError("Tavily 未返回预期的搜索结果格式。", "search_format")
    return data["results"]


def search_bing(query: str, timeout: float) -> list[dict]:
    params = urlencode({"q": query, "format": "rss"})
    _, data, _ = fetch("https://www.bing.com/search?" + params, timeout)
    return [{"url": item.findtext("link", ""), "title": item.findtext("title", ""),
             "content": item.findtext("description", "")}
            for item in ElementTree.fromstring(data).findall("./channel/item")]


def search_results(rows: list, limit: int, query: str = "") -> list[dict]:
    results, seen = [], set()
    terms = set(re.findall(r"[a-z0-9]{2,}|[\u3400-\u9fff]{2,}", query.casefold()))
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str):
            continue
        url = row["url"].strip()
        try:
            parsed, host = parse_public_url(url)
        except ValueError:
            continue
        identity = urlunsplit(("https", host, parsed.path.rstrip("/"), urlencode(sorted(
            (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}
        )), ""))
        if identity in seen:
            continue
        def clean(field, size):
            value = BeautifulSoup(str(row.get(field) or "")[:8000], "html.parser").get_text(" ")
            return " ".join(value.split())[:size]
        title, summary = clean("title", 160), clean("content", 260)
        if not title and not summary:
            continue
        text = (title + " " + summary).casefold()
        results.append((sum(term in text for term in terms),
                        {"url": url, "title": title, "summary": summary, "source": host}))
        seen.add(identity)
    if any(score for score, _ in results):
        results.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in results[:limit]]


def execute_web(action: WebAction, settings: Settings | None = None) -> dict:
    started = monotonic()
    result = _execute_web(action, settings)
    result["elapsed_ms"] = round((monotonic() - started) * 1000)
    return result


def _execute_web(action: WebAction, settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    receipt = {"tool": action.tool, "status": "ok"}
    try:
        if action.tool == "search_web":
            if not action.query.strip():
                raise WebError("请输入搜索词。", "invalid_query")
            provider = settings.web_search_provider
            if provider == "auto":
                provider = "tavily" if settings.tavily_api_key.get_secret_value() else "bing"
            receipt["provider"] = provider
            raw = (search_tavily(action.query.strip(), settings) if provider == "tavily"
                   else search_bing(action.query.strip(), settings.web_timeout_seconds))
            rows = search_results(raw, min(action.limit or 10, settings.web_search_max_results), action.query)
            return {**receipt, "results": rows, "links": [row["url"] for row in rows],
                    "has_data": bool(rows), "count": len(rows),
                    "stdout": "\n\n".join(f"{row['title']}\n{row['url']}\n{row['summary']}" for row in rows)
                    or "没有可读取的 HTTPS 搜索结果。"}
        entry, hit = get_page(action.url, settings.web_timeout_seconds,
                              cached_only=action.tool == "search_in_page")
        source = {**receipt, "url": entry.url, "requested_url": action.url, "title": entry.title,
                  "encoding": entry.encoding, "offset": action.offset, "total_chars": len(entry.body),
                  "download_truncated": entry.download_truncated, "cache_hit": hit}
        if action.tool == "search_in_page":
            if not action.query.strip():
                raise WebError("请输入页内关键词。", "invalid_query")
            matches, following = excerpts(entry.body, action.query, action.offset)
            return {**source, "matches": matches, "next_offset": following, "has_data": bool(matches),
                    "stdout": "\n\n".join(f"[{m['offset']}] {m['text']}" for m in matches)}
        visible, following = page(entry.body, action.offset)
        if not visible:
            raise WebError("指定位置没有可提取的正文。", "no_content")
        return {**source, "has_data": True, "next_offset": following, "stdout": visible}
    except WebError as exc:
        return {**receipt, "status": "failed", "stderr": str(exc), "failure_kind": exc.kind,
                "retryable": exc.retryable}
    except httpx.TimeoutException:
        return {**receipt, "status": "failed", "stderr": "网页或搜索请求超时。",
                "failure_kind": "timeout", "retryable": True}
    except (httpx.HTTPError, OSError):
        return {**receipt, "status": "failed", "stderr": "无法连接网页或搜索服务。",
                "failure_kind": "connection", "retryable": True}
    except (ValueError, LookupError, ElementTree.ParseError, ParserRejectedMarkup, RecursionError):
        return {**receipt, "status": "failed", "stderr": "网页地址无效，或返回内容无法解析。",
                "failure_kind": "parse", "retryable": False}
