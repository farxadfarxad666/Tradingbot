from __future__ import annotations

import csv
import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin

from xauusd_system.data.http import get_json, get_text


@dataclass(frozen=True)
class NewsSource:
    name: str
    url: str
    kind: str = "rss"


@dataclass(frozen=True)
class PoliticalNewsItem:
    time: datetime
    source: str
    title: str
    url: str
    risk_score: float
    category: str


DEFAULT_NEWS_SOURCES = [
    NewsSource("Federal Reserve press", "https://www.federalreserve.gov/feeds/press_all.xml"),
    NewsSource("Federal Reserve monetary", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    NewsSource("US State Department", "https://www.state.gov/rss-feed/press-releases/"),
    NewsSource("US Defense Department", "https://www.defense.gov/DesktopModules/ArticleCS/RSS.ashx?ContentType=1&Site=945&max=25"),
    NewsSource("US Justice Department", "https://www.justice.gov/news/rss?type=press_release"),
    NewsSource("US Treasury", "https://home.treasury.gov/news/press-releases", "treasury-html"),
]


BLOCK_PATTERNS = {
    "geopolitical_escalation": [
        "air strike",
        "airstrike",
        "drone attack",
        "military escalation",
        "invasion",
        "nuclear threat",
        "terrorist attack",
        "martial law",
    ],
    "commodity_supply_shock": [
        "strait of hormuz",
        "hormuz",
        "red sea missile attack",
        "red sea drone attack",
        "red sea attack",
        "oil supply shock",
        "oil tanker attack",
        "shipping disrupted",
        "shipping disruption",
        "blockade",
    ],
    "systemic_risk": [
        "banking crisis",
        "financial crisis",
        "systemic crisis",
        "credit crisis",
        "market crash",
        "liquidity crisis",
    ],
    "us_fiscal_shock": [
        "debt ceiling",
        "us default",
        "government shutdown",
        "shutdown deadline",
    ],
}

CAUTION_PATTERNS = {
    "sanctions_trade": ["sanction", "tariff", "trade war", "export controls"],
    "geopolitical_tension": ["iran", "israel", "russia", "ukraine", "china", "taiwan", "middle east"],
    "policy_risk": ["election", "fed", "fomc", "treasury", "emergency"],
    "cyber_risk": ["cyber attack", "cyberattack", "ransomware"],
}

SOFT_NOISE_PATTERNS = [
    "remarks",
    "readout",
    "statement before",
    "sentenced",
    "fraud scheme",
    "conference",
    "transparency initiative",
    "meeting with",
]


class PoliticalNewsCollector:
    def __init__(self, sources: list[NewsSource] | None = None) -> None:
        self.sources = sources or DEFAULT_NEWS_SOURCES

    def collect(
        self,
        *,
        output: str | Path = "data/raw/political_news.csv",
        include_gdelt: bool = True,
        max_items_per_source: int = 25,
    ) -> int:
        items = self.latest_items(include_gdelt=include_gdelt, max_items_per_source=max_items_per_source)
        if not items:
            existing_rows = _existing_csv_rows(output)
            if existing_rows:
                return existing_rows
        self.save_items(items, output)
        return len(items)

    def latest_items(self, *, include_gdelt: bool = True, max_items_per_source: int = 25) -> list[PoliticalNewsItem]:
        items: list[PoliticalNewsItem] = []
        for source in self.sources:
            try:
                if source.kind == "treasury-html":
                    items.extend(self._treasury_items(source, max_items_per_source))
                else:
                    items.extend(self._rss_items(source, max_items_per_source))
            except Exception:
                continue
        if include_gdelt:
            items.extend(self._gdelt_items())
        return _dedupe_items(items)

    def political_points(
        self,
        *,
        items: list[PoliticalNewsItem] | None = None,
        include_gdelt: bool = True,
        max_points: int = 12,
    ) -> list[tuple[datetime, str, float, str]]:
        source_items = items if items is not None else self.latest_items(include_gdelt=include_gdelt)
        scored_items = [item for item in source_items if item.risk_score > 0]
        scored_items = sorted(scored_items, key=lambda item: (item.time, item.risk_score), reverse=True)[:max_points]
        points = []
        for item in scored_items:
            regime = "HIGH" if item.risk_score >= 0.8 else "CAUTION" if item.risk_score >= 0.35 else "NORMAL"
            points.append(
                (
                    item.time,
                    regime,
                    item.risk_score,
                    f"{item.source} {item.category}: {item.title}",
                )
            )
        return points

    def save_items(self, items: list[PoliticalNewsItem], output: str | Path = "data/raw/political_news.csv") -> None:
        if not items and _existing_csv_rows(output):
            return
        self._write(items, output)

    @staticmethod
    def _rss_items(source: NewsSource, limit: int) -> list[PoliticalNewsItem]:
        xml_text = get_text(source.url, timeout=20)
        root = ET.fromstring(xml_text)
        items: list[PoliticalNewsItem] = []
        rss_items = root.findall("./channel/item")
        if not rss_items:
            rss_items = root.findall(".//{http://www.w3.org/2005/Atom}entry")
        for node in rss_items[:limit]:
            title = _clean_text(_xml_text(node, "title"))
            link = _xml_text(node, "link")
            if not link:
                link = node.find("{http://www.w3.org/2005/Atom}link").attrib.get("href", "") if node.find("{http://www.w3.org/2005/Atom}link") is not None else ""
            published = _xml_text(node, "pubDate") or _xml_text(node, "published") or _xml_text(node, "updated")
            event_time = _parse_news_time(published)
            score, category = score_political_headline(title)
            items.append(PoliticalNewsItem(event_time, source.name, title, link, score, category))
        return items

    @staticmethod
    def _treasury_items(source: NewsSource, limit: int) -> list[PoliticalNewsItem]:
        page = get_text(source.url, timeout=20)
        matches = re.findall(
            r"<h3[^>]*>\s*<a\s+href=\"([^\"]+)\"[^>]*>(.*?)</a>\s*</h3>",
            page,
            flags=re.IGNORECASE | re.DOTALL,
        )
        items: list[PoliticalNewsItem] = []
        for href, raw_title in matches[:limit]:
            title = _clean_text(_strip_html(raw_title))
            score, category = score_political_headline(title)
            items.append(
                PoliticalNewsItem(
                    datetime.now(timezone.utc).replace(second=0, microsecond=0),
                    source.name,
                    title,
                    urljoin(source.url, href),
                    score,
                    category,
                )
            )
        return items

    @staticmethod
    def _gdelt_items() -> list[PoliticalNewsItem]:
        query = (
            '("war escalation" OR sanctions OR "missile attack" OR "middle east" OR '
            '"russia ukraine" OR "iran israel" OR "debt ceiling" OR "government shutdown" OR '
            'tariffs OR "banking crisis" OR "oil supply" OR "red sea")'
        )
        params = {
            "query": query,
            "mode": "artlist",
            "format": "json",
            "timespan": "3d",
            "maxrecords": "30",
        }
        try:
            payload = get_json("https://api.gdeltproject.org/api/v2/doc/doc", params, timeout=45)
        except Exception:
            return []
        items: list[PoliticalNewsItem] = []
        for row in payload.get("articles", []):
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            title = _clean_text(title)
            score, category = score_political_headline(title)
            items.append(
                PoliticalNewsItem(
                    _parse_news_time(str(row.get("seendate") or "")),
                    f"GDELT/{row.get('sourceCountry') or 'global'}",
                    title,
                    str(row.get("url") or ""),
                    score,
                    category,
                )
            )
        return items

    @staticmethod
    def _write(items: list[PoliticalNewsItem], output: str | Path) -> None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["time", "source", "title", "url", "risk_score", "category"],
            )
            writer.writeheader()
            for item in items:
                writer.writerow(
                    {
                        "time": item.time.isoformat(),
                        "source": item.source,
                        "title": item.title,
                        "url": item.url,
                        "risk_score": item.risk_score,
                        "category": item.category,
                    }
                )


def score_political_headline(title: str) -> tuple[float, str]:
    text = title.lower()
    for category, patterns in BLOCK_PATTERNS.items():
        if any(_pattern_in_text(pattern, text) for pattern in patterns):
            return 0.9, category

    caution_score = 0.0
    caution_category = "general"
    for category, patterns in CAUTION_PATTERNS.items():
        matches = sum(1 for pattern in patterns if _pattern_in_text(pattern, text))
        if matches:
            score = min(0.18 + matches * 0.08, 0.45)
            if score > caution_score:
                caution_score = score
                caution_category = category

    if caution_score == 0.0:
        return 0.0, "info"

    if any(pattern in text for pattern in SOFT_NOISE_PATTERNS):
        caution_score *= 0.35

    return round(min(caution_score, 0.55), 3), caution_category


def _dedupe_items(items: list[PoliticalNewsItem]) -> list[PoliticalNewsItem]:
    by_key: dict[tuple[str, str], PoliticalNewsItem] = {}
    for item in items:
        key = (item.source, item.title.lower())
        existing = by_key.get(key)
        if existing is None or item.risk_score > existing.risk_score:
            by_key[key] = item
    return sorted(by_key.values(), key=lambda item: item.time, reverse=True)


def _existing_csv_rows(path: str | Path) -> int:
    target = Path(path)
    if not target.exists():
        return 0
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def _xml_text(node: ET.Element, name: str) -> str:
    direct = node.find(name)
    if direct is not None and direct.text:
        return direct.text.strip()
    for child in node:
        if child.tag.endswith("}" + name) and child.text:
            return child.text.strip()
    return ""


def _parse_news_time(value: str) -> datetime:
    if not value:
        return datetime.now(timezone.utc).replace(second=0, microsecond=0)
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        pass
    clean = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(clean)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc).replace(second=0, microsecond=0)


def _strip_html(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()


def _clean_text(value: str) -> str:
    cleaned = html.unescape(value).strip()
    if "â" in cleaned or "Ã" in cleaned:
        try:
            cleaned = cleaned.encode("latin1").decode("utf-8")
        except UnicodeError:
            pass
    return " ".join(cleaned.split())


def _pattern_in_text(pattern: str, text: str) -> bool:
    if " " in pattern:
        return pattern in text
    if pattern in {"sanction", "tariff", "attack", "strike"}:
        return re.search(rf"\b{re.escape(pattern)}\w*\b", text) is not None
    return re.search(rf"\b{re.escape(pattern)}\b", text) is not None
