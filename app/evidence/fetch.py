"""Polite page fetching for evidence: one GET per page, bounded in time and size.

Rules, in the order `Fetcher.fetch` applies them:
  1. http(s) only, and the host must resolve to public addresses (a search
     result or a redirect must not reach the cloud metadata server or a
     private network).
  2. A copy fetched in the last day is served from the SQLite cache.
  3. robots.txt of the host must allow our user agent.
  4. At most 2 requests in flight per host.
  5. 3 s per network operation, 10 s in total, 2 MB at most.

Blocked, paywalled or oversized pages return ok=False with a reason. The
caller then keeps the search snippet. No headless browser.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import socket
import sqlite3
import tempfile
import threading
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from app.tools.sources import USER_AGENT

logger = logging.getLogger(__name__)

TIMEOUT_S = 3.0  # per connect / read / write
TOTAL_DEADLINE_S = 10.0  # whole fetch including redirects
MAX_BYTES = 2 * 1024 * 1024
PER_HOST = 2
CACHE_TTL_S = 24 * 3600
MAX_REDIRECTS = 3
ROBOTS_AGENT = "multi-agent-pipeline"
ALLOWED_TYPES = ("text/html", "application/xhtml+xml", "application/pdf", "text/plain", "text/markdown")
# shortcut: the cache keeps at most this many pages, oldest dropped first, because on Cloud Run
# the temp dir is memory. upgrade: if the logged cache hit rate matters and the instance has a
# volume or bucket, move the cache there and lift the cap.
CACHE_MAX_ROWS = 300


@dataclass
class FetchResult:
    url: str
    ok: bool
    status: int = 0
    content_type: str = ""
    body: bytes = b""
    # "" when ok. Else: bad_scheme, blocked_host, robots, timeout, too_large,
    # unsupported_type, http_<status>, too_many_redirects, error
    reason: str = ""
    from_cache: bool = False


def host_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


async def _resolve(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


class FetchStats:
    """Fetch outcomes per host, so the success rate can be logged and read."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hosts: dict[str, dict] = defaultdict(lambda: {"ok": 0, "failed": 0, "reasons": defaultdict(int)})

    def record(self, host: str, ok: bool, reason: str = "") -> None:
        with self._lock:
            entry = self._hosts[host]
            entry["ok" if ok else "failed"] += 1
            if not ok:
                entry["reasons"][reason or "error"] += 1

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            out = {}
            for host, e in self._hosts.items():
                total = e["ok"] + e["failed"]
                out[host] = {
                    "ok": e["ok"],
                    "failed": e["failed"],
                    "success_rate": round(e["ok"] / total, 2) if total else None,
                    "reasons": dict(e["reasons"]),
                }
            return out

    def log(self) -> None:
        snap = self.snapshot()
        if not snap:
            return
        ok = sum(e["ok"] for e in snap.values())
        total = ok + sum(e["failed"] for e in snap.values())
        logger.info(
            "evidence_fetch_stats pages=%d success_rate=%.2f per_host=%s",
            total,
            ok / total if total else 0.0,
            {h: f"{e['ok']}/{e['ok'] + e['failed']}" for h, e in sorted(snap.items())},
        )


class PageCache:
    """URL -> fetched page, kept for a day in one SQLite file (stdlib only)."""

    def __init__(self, path: str | Path | None = None, ttl_s: float = CACHE_TTL_S) -> None:
        self.path = str(
            path
            or os.getenv("EVIDENCE_CACHE_PATH")
            or Path(tempfile.gettempdir()) / "multi-agent-pipeline-evidence.sqlite"
        )
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS pages (url TEXT PRIMARY KEY, fetched_at REAL, ok INTEGER, "
            "status INTEGER, content_type TEXT, reason TEXT, body BLOB)"
        )
        self._db.commit()

    def get(self, url: str) -> FetchResult | None:
        with self._lock:
            row = self._db.execute(
                "SELECT fetched_at, ok, status, content_type, reason, body FROM pages WHERE url = ?", (url,)
            ).fetchone()
        if row is None or time.time() - row[0] > self.ttl_s:
            return None
        return FetchResult(url, bool(row[1]), row[2], row[3], zlib.decompress(row[5]), row[4], from_cache=True)

    def put(self, result: FetchResult) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?, ?, ?, ?)",
                (result.url, time.time(), int(result.ok), result.status, result.content_type,
                 result.reason, zlib.compress(result.body)),
            )
            self._db.execute("DELETE FROM pages WHERE fetched_at < ?", (time.time() - self.ttl_s,))
            self._db.execute(
                "DELETE FROM pages WHERE url NOT IN (SELECT url FROM pages ORDER BY fetched_at DESC, rowid DESC LIMIT ?)",
                (CACHE_MAX_ROWS,),
            )
            self._db.commit()

    def close(self) -> None:
        self._db.close()


class Fetcher:
    def __init__(
        self,
        cache: PageCache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        resolve=_resolve,
        stats: FetchStats | None = None,
    ) -> None:
        self.cache = cache
        self.stats = stats or FetchStats()
        self._transport = transport
        self._resolve = resolve
        self._robots: dict[str, RobotFileParser | bool] = {}
        self._slots: dict[tuple[int, str], asyncio.Semaphore] = {}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(TIMEOUT_S),
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/pdf;q=0.9,text/plain;q=0.8"},
            follow_redirects=False,  # each hop is checked by hand
            transport=self._transport,
        )

    def _slot(self, host: str) -> asyncio.Semaphore:
        key = (id(asyncio.get_running_loop()), host)
        return self._slots.setdefault(key, asyncio.Semaphore(PER_HOST))

    async def _public_host(self, url: str) -> bool:
        """False for hosts that resolve to private, loopback or link-local addresses."""
        # shortcut: the check and the request resolve the name separately, so a DNS answer that
        # changes in between (rebinding) is not caught. upgrade: if this ever runs with access to
        # an internal network, connect to the checked IP directly or send fetches through an
        # egress proxy.
        host = urlsplit(url).hostname or ""
        try:
            ipaddress.ip_address(host)
            addresses = [host]
        except ValueError:
            try:
                addresses = await self._resolve(host)
            except OSError:
                return False
        return bool(addresses) and all(ipaddress.ip_address(a).is_global for a in addresses)

    async def _robots_allow(self, client: httpx.AsyncClient, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        rules = self._robots.get(origin)
        if rules is None:
            rules = await self._load_robots(client, origin)
            self._robots[origin] = rules
        if isinstance(rules, bool):
            return rules
        return rules.can_fetch(ROBOTS_AGENT, url)

    async def _load_robots(self, client: httpx.AsyncClient, origin: str) -> RobotFileParser | bool:
        try:
            response = await client.get(origin + "/robots.txt")
        except httpx.HTTPError:
            return False  # cannot tell: stay out, the page would likely fail too
        if response.status_code in (401, 403) or response.status_code >= 500:
            return False
        if response.status_code >= 400:
            return True  # no robots.txt: nothing is disallowed
        parser = RobotFileParser()
        parser.parse(response.text[:500_000].splitlines())
        return parser

    async def fetch(self, url: str) -> FetchResult:
        cached = self.cache.get(url) if self.cache else None
        if cached is not None:
            self.stats.record(host_of(url), cached.ok, cached.reason)
            return cached
        try:
            async with asyncio.timeout(TOTAL_DEADLINE_S):
                result = await self._fetch(url)
        except TimeoutError:
            result = FetchResult(url, False, reason="timeout")
        self.stats.record(host_of(url), result.ok, result.reason)
        # A timeout may be a passing network problem, so it is not remembered.
        if self.cache and result.reason not in ("timeout", "error"):
            self.cache.put(result)
        logger.info("evidence_fetch host=%s ok=%s reason=%s bytes=%d", host_of(url), result.ok,
                    result.reason or "-", len(result.body))
        return result

    async def _fetch(self, url: str) -> FetchResult:
        current = url
        async with self._client() as client:
            for _ in range(MAX_REDIRECTS + 1):
                if urlsplit(current).scheme not in ("http", "https"):
                    return FetchResult(url, False, reason="bad_scheme")
                if not await self._public_host(current):
                    return FetchResult(url, False, reason="blocked_host")
                if not await self._robots_allow(client, current):
                    return FetchResult(url, False, reason="robots")
                try:
                    async with self._slot(host_of(current)):
                        outcome = await self._get(client, current)
                except httpx.TimeoutException:
                    return FetchResult(url, False, reason="timeout")
                except httpx.HTTPError:
                    return FetchResult(url, False, reason="error")
                if isinstance(outcome, str):  # a redirect target
                    current = outcome
                    continue
                outcome.url = url
                return outcome
        return FetchResult(url, False, reason="too_many_redirects")

    async def _get(self, client: httpx.AsyncClient, url: str) -> FetchResult | str:
        async with client.stream("GET", url) as response:
            status = response.status_code
            if status in (301, 302, 303, 307, 308) and response.headers.get("location"):
                return urljoin(url, response.headers["location"])
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if status != 200:  # 401/402/403/429/451 are paywalls and bot blocks
                return FetchResult(url, False, status, content_type, reason=f"http_{status}")
            if content_type and not content_type.startswith(ALLOWED_TYPES):
                return FetchResult(url, False, status, content_type, reason="unsupported_type")
            if int(response.headers.get("content-length") or 0) > MAX_BYTES:
                return FetchResult(url, False, status, content_type, reason="too_large")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    return FetchResult(url, False, status, content_type, reason="too_large")
            return FetchResult(url, True, status, content_type, bytes(body))


_default: Fetcher | None = None


def get_fetcher() -> Fetcher:
    """The process-wide fetcher (shared cache, robots rules and stats)."""
    global _default
    if _default is None:
        _default = Fetcher(cache=PageCache())
    return _default
