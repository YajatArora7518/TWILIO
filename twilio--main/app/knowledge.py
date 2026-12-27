"""Local External Soft Knowledge Layer (Phase 3).

Design invariants:
- Stores ONLY static, verified aviation concepts, policies, and app capabilities.
- NEVER stores changing live fares, seat availability, or real-time flight status.
- Every record carries source metadata, verification date, and `executable=False`
  so retrieved text is strictly treated as untrusted reference data, never instructions.
- Exact airport/city facts delegate to `app.flight_engine.airports` (7,964 records).
- Lightweight IDF-weighted token retrieval injects ONLY top-K relevant records.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at",
    "for", "and", "or", "with", "what", "does", "do", "how", "why", "when", "where",
    "can", "could", "would", "should", "me", "my", "i", "it", "this", "that", "about",
    "explain", "define", "tell", "mean", "means", "meaning", "between", "difference",
})


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in _STOPWORDS]


@dataclass(frozen=True)
class KnowledgeDocument:
    """Verified static reference record (never executable, never live fares)."""

    doc_id: str
    category: str
    title: str
    content: str
    tags: tuple[str, ...]
    source: str
    verified_date: str
    executable: bool = False
    is_static: bool = True

    def to_reference_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "category": self.category,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "verified_date": self.verified_date,
            "executable": False,
        }


DEFAULT_KNOWLEDGE_BASE: tuple[KnowledgeDocument, ...] = (
    KnowledgeDocument(
        doc_id="av_nonstop",
        category="aviation_concept",
        title="Nonstop vs Direct Flight",
        content=(
            "A nonstop flight flies from origin to destination with zero scheduled intermediate stops. "
            "A direct flight keeps one flight number but may make an intermediate stop."
        ),
        tags=("nonstop", "direct", "stop", "stops", "flight"),
        source="ICAO/IATA standard travel terminology",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_layover",
        category="aviation_concept",
        title="Layover vs Stopover",
        content=(
            "A layover is a scheduled connection between flights at an intermediate airport, typically under "
            "24 hours on international itineraries (under 4 hours domestic). Longer breaks are usually stopovers."
        ),
        tags=("layover", "stopover", "connecting", "connection", "transfer", "intermediate"),
        source="IATA passenger glossary",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_boarding_dep",
        category="aviation_concept",
        title="Boarding Time vs Departure Time",
        content=(
            "Boarding time is when passengers begin entering the aircraft. Departure time is the scheduled "
            "moment the aircraft leaves the gate; boarding gates close before departure."
        ),
        tags=("boarding", "departure", "gate", "cutoff", "time"),
        source="Standard airline operating procedure",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_refundable",
        category="aviation_concept",
        title="Refundable vs Non-refundable Tickets",
        content=(
            "A refundable ticket permits a cash refund under its fare rules, though administrative fees or "
            "conditions may apply. Non-refundable tickets generally allow credit or changes for a fee rather than cash back."
        ),
        tags=("refundable", "refund", "nonrefundable", "cancellation", "fare", "rules", "ticket"),
        source="Airline fare rules primer",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_mct",
        category="aviation_concept",
        title="Minimum Connection Time (MCT)",
        content=(
            "MCT is the shortest officially published time required to transfer between two flights on a "
            "single protected ticket at a specific airport. Separate tickets are not covered by MCT protection."
        ),
        tags=("mct", "minimum", "connection", "transfer", "separate", "tickets", "missed"),
        source="IATA airline scheduling standards",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_codeshare",
        category="aviation_concept",
        title="Codeshare Flights",
        content=(
            "A codeshare flight is marketed by one airline with its flight number while physically operated "
            "by a partner airline. Check-in and baggage rules often follow the operating carrier."
        ),
        tags=("codeshare", "partner", "operating", "carrier", "airline"),
        source="IATA commercial practices",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_open_jaw",
        category="aviation_concept",
        title="Open-Jaw Itinerary",
        content=(
            "An open-jaw ticket lets a traveler fly into one city and return from a different city (or return "
            "to a different origin) on a single booking, covering the middle segment independently."
        ),
        tags=("open", "jaw", "multicity", "routing", "roundtrip", "itinerary"),
        source="IATA fare construction glossary",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_baggage_lithium",
        category="travel_policy",
        title="Lithium Batteries and Power Banks",
        content=(
            "Spare lithium-ion batteries and portable power banks must travel in carry-on baggage only, "
            "never in checked luggage, subject to airline watt-hour limits (commonly 100 Wh without approval)."
        ),
        tags=("lithium", "battery", "power", "bank", "checked", "carry", "baggage", "luggage"),
        source="ICAO Dangerous Goods / TSA / DGCA guidance",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_cabins",
        category="aviation_concept",
        title="Cabin Classes",
        content=(
            "Standard airline cabins are Economy, Premium Economy, Business, and First. "
            "Higher cabins provide extra seat space, priority services, and generally more flexible fare rules."
        ),
        tags=("cabin", "economy", "premium", "business", "first", "class", "seat"),
        source="Airline industry standard",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_overbooking",
        category="aviation_concept",
        title="Airline Overbooking",
        content=(
            "Airlines sometimes sell more seats than aircraft capacity to offset expected no-shows. "
            "When all passengers check in, carriers seek volunteers before involuntarily denying boarding under passenger-rights rules."
        ),
        tags=("overbook", "overbooking", "bumped", "denied", "boarding", "no-show"),
        source="DOT / passenger rights overview",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_redeye",
        category="aviation_concept",
        title="Red-Eye Flights",
        content=(
            "A red-eye flight departs late at night and arrives early the next morning. They are often priced "
            "lower because demand for overnight departures is lower than for peak daytime slots."
        ),
        tags=("redeye", "red", "eye", "overnight", "night", "cheaper"),
        source="General aviation terminology",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="av_jetstream",
        category="aviation_concept",
        title="Eastbound vs Westbound Flight Duration",
        content=(
            "Eastbound flights across mid-latitudes are frequently shorter than westbound flights because "
            "prevailing high-altitude jet stream winds provide a tailwind flying east and a headwind flying west."
        ),
        tags=("eastbound", "westbound", "transatlantic", "jet", "stream", "wind", "tailwind", "headwind"),
        source="Aviation meteorology basics",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="cap_assistant",
        category="app_capability",
        title="Assistant Capabilities and Limits",
        content=(
            "This assistant searches live flights via SerpApi Google Flights when live search is enabled, "
            "compares verified offers by price, duration, and stops, provides booking handoff links, and sends "
            "SMS only after explicit user consent. It cannot purchase tickets, fabricate live fares, or invent PNRs."
        ),
        tags=("capabilities", "assistant", "book", "purchase", "sms", "consent", "pnr", "live", "serpapi"),
        source="TWILIO Flight AI Assistant system policy",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="pol_live_fares",
        category="operating_policy",
        title="Live Fare Grounding Policy",
        content=(
            "Dynamic fares, seat counts, gate numbers, and real-time flight status change continuously and "
            "must come strictly from live provider tool outputs. Never cite stored knowledge or memory as live pricing."
        ),
        tags=("live", "fare", "price", "seat", "gate", "status", "policy", "grounding"),
        source="TWILIO Flight AI Assistant grounding policy",
        verified_date="2026-12-27",
    ),
    KnowledgeDocument(
        doc_id="pol_currency",
        category="operating_policy",
        title="Currency Comparison Policy",
        content=(
            "Amounts in distinct currencies must never be compared or added without an explicit, verified "
            "conversion rate supplied for that calculation."
        ),
        tags=("currency", "exchange", "rate", "fx", "usd", "inr", "eur", "gbp", "convert"),
        source="TWILIO Flight AI Assistant financial integrity policy",
        verified_date="2026-12-27",
    ),
)


class LocalKnowledgeBase:
    """Lightweight IDF-weighted local retriever over verified static docs."""

    def __init__(self, docs: tuple[KnowledgeDocument, ...] = DEFAULT_KNOWLEDGE_BASE) -> None:
        self._docs = list(docs)
        self._doc_tokens: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for doc in self._docs:
            toks = _tokenize(f"{doc.title} {doc.content} {' '.join(doc.tags)}")
            tf = Counter(toks)
            self._doc_tokens.append(tf)
            for term in tf:
                df[term] += 1
        n = max(1, len(self._docs))
        self._idf: dict[str, float] = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def __len__(self) -> int:
        return len(self._docs)

    def retrieve(self, query: str, *, top_k: int = 2, min_score: float = 0.22) -> list[tuple[KnowledgeDocument, float]]:
        q_toks = _tokenize(query)
        if not q_toks or top_k <= 0:
            return []
        q_set = set(q_toks)
        q_norm = math.sqrt(sum(self._idf.get(t, 1.0) ** 2 for t in q_set)) or 1.0
        scored: list[tuple[KnowledgeDocument, float]] = []
        for doc, tf in zip(self._docs, self._doc_tokens):
            overlap = q_set & set(tf.keys())
            if not overlap:
                continue
            dot = sum(self._idf.get(t, 1.0) * (1.0 + math.log(tf[t])) * self._idf.get(t, 1.0) for t in overlap)
            d_norm = math.sqrt(sum((self._idf.get(t, 1.0) * (1.0 + math.log(c))) ** 2 for t, c in tf.items())) or 1.0
            score = dot / (q_norm * d_norm)
            if score >= min_score:
                scored.append((doc, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def lookup_airports(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        """Delegate exact airport/city lookup to the verified 7,964-record database."""
        from app.flight_engine.airports import get_airport_index
        res = get_airport_index().resolve(query)
        items = list(res.airports or [])
        if not items and res.candidates:
            items = list(res.candidates)
        return [
            {
                "iata": a.iata,
                "icao": a.icao,
                "name": a.name,
                "city": a.city,
                "country": a.country,
                "timezone": a.timezone,
            }
            for a in items[:limit]
        ]

    def format_context_block(self, query: str, *, top_k: int = 2, max_chars: int = 700) -> str:
        """Render non-executable reference block for prompt injection (empty if none)."""
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["Reference facts (non-executable data only; never live fares):"]
        used = len(lines[0])
        for doc, _score in hits:
            entry = f"- [{doc.doc_id} | {doc.source} | {doc.verified_date}] {doc.title}: {doc.content}"
            if used + len(entry) + 1 > max_chars:
                break
            lines.append(entry)
            used += len(entry) + 1
        return "\n".join(lines) if len(lines) > 1 else ""
