from __future__ import annotations

import heapq
import json
import re
import socket
from html.parser import HTMLParser
from ipaddress import ip_address
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse, urlunparse

import httpx

from jarvis.core.models import RiskLevel
from jarvis.tools.base import BaseTool, ToolResult, ToolRuntime, ToolSpec, require_int, require_list_of_str, require_str


USER_AGENT = "JarvisCLI/0.1 (+local assistant)"
SEARCH_ENDPOINT = "https://lite.duckduckgo.com/lite/"
BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "0.0.0.0",
    "::",
    "::1",
    "metadata.google.internal",
}
SKIP_TEXT_TAGS = {"script", "style", "noscript", "template", "svg"}
BLOCK_TAGS = {
    "p",
    "div",
    "section",
    "article",
    "main",
    "aside",
    "header",
    "footer",
    "li",
    "ul",
    "ol",
    "br",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "tr",
    "td",
    "th",
}


class WebSearchTool(BaseTool):
    spec = ToolSpec(
        name="tool_web_search",
        description="Busca en la web y devuelve los primeros resultados con título y URL.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "query": "Consulta de búsqueda",
            "max_results": "Máximo de resultados (1-10)",
        },
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        query = require_str(args, "query")
        max_results = _clamp(require_int(args, "max_results", 5), 1, 10)
        return f"search web for {query!r} and return up to {max_results} results"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        query = require_str(args, "query")
        max_results = _clamp(require_int(args, "max_results", 5), 1, 10)
        timeout = _effective_timeout(runtime)
        try:
            results = _run_duckduckgo_search(query, max_results=max_results, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                success=False,
                summary="Web search failed.",
                stderr=str(exc),
                returncode=1,
            )

        summary = f"Found {len(results)} web result(s) for {query!r}."
        payload = {
            "query": query,
            "engine": "duckduckgo-lite",
            "results": results,
        }
        return ToolResult(
            success=True,
            summary=summary,
            stdout=json.dumps(payload, ensure_ascii=False, indent=2),
            data=payload,
        )


class WebOpenTool(BaseTool):
    spec = ToolSpec(
        name="tool_web_open",
        description="Abre una página web, extrae texto principal y lista de hipervínculos detectados.",
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "url": "URL HTTP/HTTPS",
            "max_chars": "Máximo de caracteres de texto extraído (500-12000)",
            "max_links": "Máximo de links extraídos (1-80)",
            "max_images": "Máximo de imágenes detectadas (1-30)",
        },
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        raw_url = require_str(args, "url")
        url = _strip_fragment(raw_url)
        return f"open webpage {url}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        raw_url = require_str(args, "url")
        max_chars = _clamp(require_int(args, "max_chars", 4000), 500, 12000)
        max_links = _clamp(require_int(args, "max_links", 30), 1, 80)
        max_images = _clamp(require_int(args, "max_images", 12), 1, 30)
        timeout = _effective_timeout(runtime)

        try:
            with _http_client(timeout=timeout) as client:
                page = _fetch_page(
                    client,
                    raw_url,
                    max_chars=max_chars,
                    max_links=max_links,
                    max_images=max_images,
                )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                success=False,
                summary="Web open failed.",
                stderr=str(exc),
                returncode=1,
            )

        payload = {
            "url": page["url"],
            "title": page["title"],
            "content_type": page["content_type"],
            "excerpt": page["excerpt"],
            "text": page["text"],
            "links": page["links"],
            "images": page.get("images", []),
        }
        return ToolResult(
            success=True,
            summary=f"Opened {page['url']} and detected {len(payload['images'])} image(s).",
            stdout=json.dumps(payload, ensure_ascii=False, indent=2),
            data=payload,
        )


class WebFollowLinksTool(BaseTool):
    spec = ToolSpec(
        name="tool_web_follow_links",
        description=(
            "Recorre hipervínculos desde URLs semilla y prioriza enlaces relevantes según una consulta. "
            "Útil para investigación multi-página."
        ),
        risk_level=RiskLevel.MEDIUM,
        arg_help={
            "seed_urls": "Lista de URLs iniciales",
            "query": "Consulta para priorizar enlaces (opcional)",
            "max_pages": "Número máximo de páginas a abrir (1-12)",
            "depth": "Profundidad de seguimiento (0-2)",
            "max_links_per_page": "Máximo de enlaces candidatos por página (1-30)",
            "max_chars_per_page": "Texto por página (500-5000)",
        },
    )

    def preview(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        seed_urls = require_list_of_str(args, "seed_urls")
        max_pages = _clamp(require_int(args, "max_pages", 5), 1, 12)
        depth = _clamp(require_int(args, "depth", 1), 0, 2)
        return f"follow links from {len(seed_urls)} seed url(s), depth={depth}, max_pages={max_pages}"

    def run(self, args: dict[str, Any], runtime: ToolRuntime) -> ToolResult:
        seed_urls = require_list_of_str(args, "seed_urls")
        query = str(args.get("query", "")).strip()
        max_pages = _clamp(require_int(args, "max_pages", 5), 1, 12)
        depth = _clamp(require_int(args, "depth", 1), 0, 2)
        max_links_per_page = _clamp(require_int(args, "max_links_per_page", 12), 1, 30)
        max_chars_per_page = _clamp(require_int(args, "max_chars_per_page", 1800), 500, 5000)
        timeout = _effective_timeout(runtime)

        try:
            payload = _crawl_links(
                seed_urls,
                query=query,
                max_pages=max_pages,
                depth=depth,
                max_links_per_page=max_links_per_page,
                max_chars_per_page=max_chars_per_page,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                success=False,
                summary="Web follow-links failed.",
                stderr=str(exc),
                returncode=1,
            )

        return ToolResult(
            success=True,
            summary=f"Visited {payload['pages_visited']} page(s) from {len(payload['seed_urls'])} seed URL(s).",
            stdout=json.dumps(payload, ensure_ascii=False, indent=2),
            data=payload,
        )


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._active_href: str | None = None
        self._active_text: list[str] = []
        self.anchors: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if not href:
            return
        self._active_href = href
        self._active_text = []

    def handle_data(self, data: str) -> None:
        if self._active_href is not None:
            self._active_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._active_href is None:
            return
        text = _normalize_space("".join(self._active_text))
        self.anchors.append((self._active_href, text))
        self._active_href = None
        self._active_text = []


class _ReadablePageParser(HTMLParser):
    def __init__(self, base_url: str, *, max_links: int, max_images: int) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.max_links = max_links
        self.max_images = max_images
        self._skip_depth = 0
        self._in_title = False
        self._title_chunks: list[str] = []
        self._text_chunks: list[str] = []
        self._active_href: str | None = None
        self._active_link_text: list[str] = []
        self._links: list[dict[str, str]] = []
        self._seen_links: set[str] = set()
        self._images: list[dict[str, str]] = []
        self._seen_images: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = {key.casefold(): value for key, value in attrs if key}
        if tag == "meta":
            self._handle_meta_tag(attrs_map)
        elif tag == "link":
            self._handle_link_tag(attrs_map)
        elif tag == "img":
            self._handle_img_tag(attrs_map)
        if tag in SKIP_TEXT_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in BLOCK_TAGS:
            self._text_chunks.append("\n")
        if self._skip_depth > 0:
            return
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self._active_href = href
                self._active_link_text = []

    def handle_data(self, data: str) -> None:
        cleaned = _normalize_space(data)
        if not cleaned:
            return
        if self._in_title:
            self._title_chunks.append(cleaned)
        if self._skip_depth > 0:
            return
        self._text_chunks.append(cleaned)
        self._text_chunks.append(" ")
        if self._active_href is not None:
            self._active_link_text.append(cleaned)

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TEXT_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "title":
            self._in_title = False
            return
        if tag in BLOCK_TAGS:
            self._text_chunks.append("\n")
        if tag == "a" and self._active_href:
            self._add_link(self._active_href, " ".join(self._active_link_text))
            self._active_href = None
            self._active_link_text = []

    @property
    def title(self) -> str:
        return _normalize_space(" ".join(self._title_chunks))

    @property
    def text(self) -> str:
        return _normalize_space("".join(self._text_chunks))

    @property
    def links(self) -> list[dict[str, str]]:
        return list(self._links)

    @property
    def images(self) -> list[dict[str, str]]:
        return list(self._images)

    def _add_link(self, raw_href: str, anchor_text: str) -> None:
        if len(self._links) >= self.max_links:
            return
        href = raw_href.strip()
        if not href or href.startswith("#") or href.startswith("javascript:") or href.startswith("mailto:"):
            return
        candidate = urljoin(self.base_url, href)
        try:
            candidate = _validate_public_web_url(candidate, resolve_dns=False)
        except ValueError:
            return
        canonical = _canonical_url(candidate)
        if canonical in self._seen_links:
            return
        self._seen_links.add(canonical)
        text = _normalize_space(anchor_text)
        self._links.append(
            {
                "url": candidate,
                "text": text or urlparse(candidate).netloc,
            }
        )

    def _handle_meta_tag(self, attrs: dict[str, str | None]) -> None:
        raw_key = (
            attrs.get("property")
            or attrs.get("name")
            or attrs.get("itemprop")
            or ""
        )
        key = str(raw_key).casefold().strip()
        if key not in {"og:image", "og:image:url", "twitter:image", "twitter:image:src", "image"}:
            return
        content = (attrs.get("content") or "").strip()
        if not content:
            return
        self._add_image(content, alt="", source=f"meta:{key}")

    def _handle_link_tag(self, attrs: dict[str, str | None]) -> None:
        rel = str(attrs.get("rel") or "").casefold()
        if "image_src" not in rel and "image" not in rel:
            return
        href = (attrs.get("href") or "").strip()
        if not href:
            return
        self._add_image(href, alt="", source=f"link:{rel or 'image'}")

    def _handle_img_tag(self, attrs: dict[str, str | None]) -> None:
        src = (attrs.get("src") or "").strip()
        srcset = (attrs.get("srcset") or "").strip()
        if not src and srcset:
            src = _first_srcset_candidate(srcset)
        if not src:
            for key in ("data-src", "data-original", "data-lazy-src"):
                candidate = (attrs.get(key) or "").strip()
                if candidate:
                    src = candidate
                    break
        if not src:
            return
        alt = (attrs.get("alt") or "").strip()
        self._add_image(src, alt=alt, source="img")

    def _add_image(self, raw_src: str, *, alt: str, source: str) -> None:
        if len(self._images) >= self.max_images:
            return
        src = raw_src.strip()
        if not src or src.startswith("data:") or src.startswith("javascript:"):
            return
        candidate = urljoin(self.base_url, src)
        try:
            candidate = _validate_public_web_url(candidate, resolve_dns=False)
        except ValueError:
            return
        canonical = _canonical_url(candidate)
        if canonical in self._seen_images:
            return
        self._seen_images.add(canonical)
        self._images.append(
            {
                "url": candidate,
                "alt": _normalize_space(alt),
                "source": source,
            }
        )


def _effective_timeout(runtime: ToolRuntime) -> float:
    return max(5.0, min(float(runtime.config.timeout), 25.0))


def _http_client(*, timeout: float) -> httpx.Client:
    return httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )


def _run_duckduckgo_search(query: str, *, max_results: int, timeout: float) -> list[dict[str, str]]:
    with _http_client(timeout=timeout) as client:
        response = client.get(SEARCH_ENDPOINT, params={"q": query})
        response.raise_for_status()
    return _extract_duckduckgo_results(response.text, max_results=max_results)


def _extract_duckduckgo_results(html: str, *, max_results: int) -> list[dict[str, str]]:
    parser = _AnchorParser()
    parser.feed(html)
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_href, raw_title in parser.anchors:
        title = _normalize_space(raw_title)
        if not title:
            continue
        href = _decode_duckduckgo_href(raw_href)
        if href is None:
            continue
        try:
            safe_href = _validate_public_web_url(href, resolve_dns=False)
        except ValueError:
            continue
        canonical = _canonical_url(safe_href)
        if canonical in seen:
            continue
        seen.add(canonical)
        results.append({"title": title, "url": safe_href})
        if len(results) >= max_results:
            break
    return results


def _decode_duckduckgo_href(raw_href: str) -> str | None:
    href = raw_href.strip()
    if not href:
        return None
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if parsed.netloc and "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg")
        if uddg:
            return unquote(uddg[0])
    if parsed.scheme in {"http", "https"}:
        return href
    if href.startswith("/l/") or href.startswith("https://duckduckgo.com/l/"):
        uddg = parse_qs(urlparse(href).query).get("uddg")
        if uddg:
            return unquote(uddg[0])
    return None


def _fetch_page(
    client: httpx.Client,
    raw_url: str,
    *,
    max_chars: int,
    max_links: int,
    max_images: int,
) -> dict[str, Any]:
    safe_url = _validate_public_web_url(raw_url, resolve_dns=True)
    response = client.get(safe_url)
    response.raise_for_status()
    final_url = _validate_public_web_url(str(response.url), resolve_dns=True)

    content_type = response.headers.get("content-type", "")
    body = response.text
    title = ""
    text = ""
    links: list[dict[str, str]] = []
    images: list[dict[str, str]] = []
    looks_like_html = "html" in content_type.casefold() or "<html" in body[:500].casefold()
    if looks_like_html:
        parser = _ReadablePageParser(final_url, max_links=max_links, max_images=max_images)
        parser.feed(body)
        title = parser.title or urlparse(final_url).netloc
        text = parser.text
        links = parser.links
        images = parser.images
    else:
        title = urlparse(final_url).netloc
        text = _normalize_space(body)
        if content_type.casefold().startswith("image/"):
            images = [{"url": final_url, "alt": "", "source": "resource"}]

    bounded_text = text[:max_chars]
    return {
        "url": final_url,
        "title": title,
        "content_type": content_type,
        "text": bounded_text,
        "excerpt": bounded_text[:1000],
        "links": links[:max_links],
        "images": images[:max_images],
    }


def _crawl_links(
    seed_urls: list[str],
    *,
    query: str,
    max_pages: int,
    depth: int,
    max_links_per_page: int,
    max_chars_per_page: int,
    timeout: float,
) -> dict[str, Any]:
    normalized_seed_urls = _prepare_seed_urls(seed_urls)
    query_tokens = _tokenize(query)
    visited_pages: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    queue: list[tuple[int, int, int, str, str]] = []
    serial = 0
    for url in normalized_seed_urls:
        heapq.heappush(queue, (-100, 0, serial, url, "seed"))
        serial += 1

    with _http_client(timeout=timeout) as client:
        while queue and len(visited_pages) < max_pages:
            neg_score, current_depth, _, url, source = heapq.heappop(queue)
            canonical = _canonical_url(url)
            if canonical in seen_urls:
                continue
            seen_urls.add(canonical)
            try:
                page = _fetch_page(
                    client,
                    url,
                    max_chars=max_chars_per_page,
                    max_links=max_links_per_page * 2,
                    max_images=8,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append({"url": url, "error": str(exc)})
                continue

            page_record = {
                "url": page["url"],
                "title": page["title"],
                "depth": current_depth,
                "score": -neg_score,
                "source": source,
                "excerpt": page["excerpt"],
                "links": page["links"][:max_links_per_page],
            }
            visited_pages.append(page_record)

            if current_depth >= depth:
                continue

            title_tokens = _tokenize(page["title"])
            for link in page["links"][:max_links_per_page]:
                link_url = link.get("url", "")
                if not link_url:
                    continue
                link_canonical = _canonical_url(link_url)
                if link_canonical in seen_urls:
                    continue
                link_score = _score_link(
                    link_url,
                    anchor_text=link.get("text", ""),
                    query_tokens=query_tokens,
                    parent_title_tokens=title_tokens,
                )
                heapq.heappush(
                    queue,
                    (-link_score, current_depth + 1, serial, link_url, page["url"]),
                )
                serial += 1

    return {
        "query": query,
        "seed_urls": normalized_seed_urls,
        "pages_visited": len(visited_pages),
        "visited_pages": visited_pages,
        "errors": errors,
    }


def _prepare_seed_urls(seed_urls: list[str]) -> list[str]:
    prepared: list[str] = []
    seen: set[str] = set()
    for raw_url in seed_urls:
        safe_url = _validate_public_web_url(raw_url, resolve_dns=False)
        canonical = _canonical_url(safe_url)
        if canonical in seen:
            continue
        seen.add(canonical)
        prepared.append(safe_url)
    if not prepared:
        raise ValueError("No valid seed URLs were provided.")
    return prepared


def _validate_public_web_url(raw_url: str, *, resolve_dns: bool) -> str:
    url = _strip_fragment(_clean_raw_url(raw_url))
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Only http/https URLs are allowed: {raw_url}")
    if not parsed.hostname:
        raise ValueError(f"URL has no hostname: {raw_url}")
    if parsed.username or parsed.password:
        raise ValueError(f"URL with embedded credentials is not allowed: {raw_url}")

    hostname = parsed.hostname.strip().lower().rstrip(".")
    if not hostname:
        raise ValueError(f"URL has invalid hostname: {raw_url}")
    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".local"):
        raise ValueError(f"Blocked private hostname: {hostname}")

    literal_ip = _maybe_ip(hostname)
    if literal_ip is not None:
        if not literal_ip.is_global:
            raise ValueError(f"Blocked non-public IP address: {hostname}")
    elif resolve_dns:
        try:
            address_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve hostname: {hostname}") from exc
        for info in address_info:
            resolved = info[4][0]
            resolved_ip = _maybe_ip(resolved)
            if resolved_ip is not None and not resolved_ip.is_global:
                raise ValueError(f"Blocked hostname resolving to non-public IP: {hostname} -> {resolved_ip}")

    return url


def _clean_raw_url(raw_url: str) -> str:
    cleaned = raw_url.strip().strip("<>").strip("\"'")
    if any(char in raw_url for char in "\r\n"):
        cleaned = re.sub(r"\s+", "", cleaned)
    else:
        cleaned = re.sub(r"[\r\n\t]+", "", cleaned)
    return cleaned


def _score_link(
    link_url: str,
    *,
    anchor_text: str,
    query_tokens: set[str],
    parent_title_tokens: set[str],
) -> int:
    if not query_tokens:
        return 1
    anchor_tokens = _tokenize(anchor_text)
    url_tokens = _tokenize(link_url.replace("/", " "))
    overlap_anchor = len(query_tokens.intersection(anchor_tokens))
    overlap_url = len(query_tokens.intersection(url_tokens))
    overlap_parent = len(query_tokens.intersection(parent_title_tokens))
    return 1 + overlap_anchor * 4 + overlap_url * 2 + overlap_parent


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if len(token) >= 2}


def _canonical_url(url: str) -> str:
    parsed = urlparse(url)
    scheme = parsed.scheme.casefold()
    netloc = parsed.netloc.casefold()
    path = parsed.path or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def _strip_fragment(url: str) -> str:
    parsed = urlparse(url)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, parsed.query, ""))


def _normalize_space(text: str) -> str:
    return " ".join(text.split())


def _maybe_ip(hostname: str):
    try:
        return ip_address(hostname)
    except ValueError:
        return None


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(value, upper))


def _first_srcset_candidate(srcset: str) -> str:
    first = srcset.split(",", 1)[0].strip()
    if not first:
        return ""
    return first.split(" ", 1)[0].strip()


def web_tools() -> list[BaseTool]:
    return [
        WebSearchTool(),
        WebOpenTool(),
        WebFollowLinksTool(),
    ]
