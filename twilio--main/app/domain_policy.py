"""Context-aware Flight Domain Policy & Booking-URL Grounding (SkyLine).

Design invariants:
- Maintainable JSON policy (`config/domain_policy.json`) — NOT a giant word blacklist.
- Semantic context beats isolated words: if a message has an air-travel intent
  (baggage, carry-on, flying to a city, active trip reply), it stays IN SCOPE
  even if it mentions cricket, laptops, programming, concerts, or movies.
- Zero fake human-agent transfers (`human_support_configured=false` handled honestly).
- Zero fabricated booking URLs (`ground_booking_urls` strips any URL not in the
  current session's verified provider/handoff outputs).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

_POLICY_PATH = Path(__file__).resolve().parents[1] / "config" / "domain_policy.json"

_URL_RE = re.compile(r"https?://[^\s)\]>'\"]+", re.I)
_PREFIX_OR_URL_TAIL_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"https?://\S*"
    r"|https?:/?[^\s/]\S*"
    r"|www\.\S*"
    r"|(?:h(?:t(?:t(?:p(?:s?(?::(?:/(?:/ )?)?)?)?)?)?)?|w(?:w(?:w\.?)?)?)$"
    r")",
    re.IGNORECASE,
)
_FULL_URL_OR_MALFORMED_RE = re.compile(
    r"^(?:https?://\S*|https?:/?[^\s/]\S*|www\.\S*)$",
    re.IGNORECASE,
)
_TRAIL_PUNCT = frozenset(".,;:!?'\"<>")


def _normalize_allowed_urls(verified_urls: Iterable[str]) -> set[str]:
    return {u.strip().rstrip(".,;:") for u in verified_urls if u and u.strip()}


def _split_url_and_trailing_punct(token: str, allowed: set[str]) -> tuple[str, str]:
    """Separate wrapper/sentence punctuation from a URL while keeping balanced parens."""
    if token in allowed:
        return token, ""
    cand = token
    suffix: list[str] = []
    while cand:
        if cand in allowed:
            break
        last = cand[-1]
        if last == ")" and cand.count(")") > cand.count("("):
            suffix.append(last)
            cand = cand[:-1]
        elif last == "]" and cand.count("]") > cand.count("["):
            suffix.append(last)
            cand = cand[:-1]
        elif last in _TRAIL_PUNCT:
            suffix.append(last)
            cand = cand[:-1]
        else:
            break
    return cand, "".join(reversed(suffix))


class StreamingUrlGuard:
    """Incremental cross-chunk URL grounder for both `chat` and `voice` streams."""

    def __init__(
        self,
        verified_urls: Iterable[str] = (),
        *,
        mode: str = "chat",
        max_label_chars: int = 160,
        max_url_chars: int = 2048,
    ) -> None:
        self._allowed = _normalize_allowed_urls(verified_urls)
        self._mode = "voice" if mode == "voice" else "chat"
        self._max_label_chars = max_label_chars
        self._max_url_chars = max_url_chars
        self._buf = ""
        self.stripped_urls: list[str] = []

    def update_verified_urls(self, verified_urls: Iterable[str]) -> None:
        self._allowed = _normalize_allowed_urls(verified_urls)

    def _replacement(self) -> str:
        return "unverified link removed" if self._mode == "voice" else "[unverified link removed]"

    def _format_verified_bare(self, url: str) -> str:
        return "link available" if self._mode == "voice" else url

    def _format_verified_md(self, label: str, url: str) -> str:
        return f"{label} (link available)" if self._mode == "voice" else f"[{label}]({url})"

    def _is_verified_bare(self, url: str) -> bool:
        low = url.lower()
        if not (low.startswith("http://") or low.startswith("https://")):
            return False
        return url in self._allowed

    def _is_verified_target(self, target: str) -> bool:
        cleaned = target.strip()
        if cleaned.startswith("<") and cleaned.endswith(">") and len(cleaned) > 2:
            cleaned = cleaned[1:-1].strip()
        if any(ch.isspace() for ch in cleaned):
            return False
        return cleaned in self._allowed

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        return self._drain(flush=False)

    def flush(self) -> str:
        if not self._buf:
            return ""
        return self._drain(flush=True)

    def _drain(self, *, flush: bool) -> str:
        buf = self._buf
        n = len(buf)
        i = 0
        out: list[str] = []
        hold_from: int | None = None

        while i < n:
            b_idx = buf.find("[", i)
            m_url = _PREFIX_OR_URL_TAIL_RE.search(buf, i)
            u_idx = m_url.start() if m_url else None

            if b_idx == -1 and u_idx is None:
                out.append(buf[i:])
                i = n
                break

            if b_idx != -1 and (u_idx is None or b_idx < u_idx):
                if b_idx > i:
                    out.append(buf[i:b_idx])
                j = b_idx + 1
                close_b = -1
                abort_md = False
                while j < n:
                    ch = buf[j]
                    if ch == "]":
                        close_b = j
                        break
                    if ch == "[" or (j - b_idx) > self._max_label_chars:
                        abort_md = True
                        break
                    if ch == "\n" and j + 1 < n and buf[j + 1] == "\n":
                        abort_md = True
                        break
                    j += 1

                if abort_md:
                    out.append(buf[b_idx])
                    i = b_idx + 1
                    continue
                if close_b == -1:
                    if not flush:
                        hold_from = b_idx
                        break
                    out.append(buf[b_idx:])
                    i = n
                    break

                after_b = close_b + 1
                if after_b >= n:
                    if not flush:
                        hold_from = b_idx
                        break
                    out.append(buf[b_idx:])
                    i = n
                    break
                if buf[after_b] != "(":
                    out.append(buf[b_idx:after_b])
                    i = after_b
                    continue

                k = after_b + 1
                depth = 1
                oversized_or_para = False
                while k < n and depth > 0:
                    ch = buf[k]
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                    elif ch == "\n" and k + 1 < n and buf[k + 1] == "\n":
                        oversized_or_para = True
                        break
                    k += 1
                    if (k - b_idx) > self._max_url_chars:
                        oversized_or_para = True
                        break

                if depth > 0:
                    if not flush and not oversized_or_para:
                        hold_from = b_idx
                        break
                    raw_target = buf[after_b + 1 : k].strip()
                    self.stripped_urls.append(raw_target or buf[b_idx:k])
                    out.append(self._replacement())
                    i = k
                    continue

                label = buf[b_idx + 1 : close_b]
                raw_target = buf[after_b + 1 : k - 1].strip()
                if self._is_verified_target(raw_target):
                    cleaned_t = (
                        raw_target[1:-1].strip()
                        if raw_target.startswith("<") and raw_target.endswith(">")
                        else raw_target
                    )
                    out.append(self._format_verified_md(label, cleaned_t))
                else:
                    self.stripped_urls.append(raw_target)
                    out.append(self._replacement())
                i = k
                continue

            assert m_url is not None and u_idx is not None
            if u_idx > i:
                out.append(buf[i:u_idx])
            tok = m_url.group(0)
            end = m_url.end()

            if end == n and not flush and (n - u_idx) <= self._max_url_chars:
                hold_from = u_idx
                break

            if not _FULL_URL_OR_MALFORMED_RE.match(tok):
                if tok.lower() in {"http:", "https:", "http:/", "https:/"}:
                    self.stripped_urls.append(tok)
                    out.append(self._replacement())
                else:
                    out.append(tok)
                i = end
                continue

            cand, trailing = _split_url_and_trailing_punct(tok, self._allowed)
            if self._is_verified_bare(cand):
                out.append(self._format_verified_bare(cand) + trailing)
            else:
                self.stripped_urls.append(cand)
                out.append(self._replacement() + trailing)
            i = end

        self._buf = buf[hold_from:] if hold_from is not None else ""
        return "".join(out)

# Air-travel action / context signals (take precedence over unrelated topic words!)
_FLIGHT_DOMAIN_RE = re.compile(
    r"\b(?:flights?|fly(?:ing)?|airports?|airlines?|airfare|fare|ticket(?:s|ing)?|airplanes?|aircraft|planes?|cabin|"
    r"baggage|luggage|carry[\s-]?on|checked\s+bag|cabin\s+bag|hand\s+luggage|"
    r"boarding|check[\s-]?in|gate|terminal|layover|stopover|non[\s-]?stop|direct\s+flight|"
    r"connecting|itinerary|round[\s-]?trip|one[\s-]?way|multi[\s-]?city|open[\s-]?jaw|"
    r"passport|visa|immigration|customs|tsa|dgca|security\s+check|power\s+bank|lithium|"
    r"seat(?:s|\s+map)?|window\s+seat|aisle|economy|business\s+class|first\s+class|"
    r"premium\s+economy|refundable|refund|overbook|codeshare|red[\s-]?eye|pnr|iata|"
    r"book(?:ing)?|reserve|cancel\s+(?:my\s+)?(?:flight|search|ticket)|delay(?:ed)?|"
    r"turbulence|jet\s+lag|take\s*off|landing|departure|arrival|carry\s+(?:a|an|my|the)|"
    r"bring\s+(?:a|an|my|the).{0,25}\b(?:plane|flight|cabin|luggage|bag))\b",
    re.I,
)
_ROUTE_INTENT_RE = re.compile(
    r"\b(?:(?:from|frm)\s+[a-z]{2,}\s+to\s+[a-z]{2,}|(?:go(?:ing)?|travel(?:ing)?|fly(?:ing)?)\s+(?:from|frm|to)\s+[a-z]{2,})\b",
    re.I,
)
_HUMAN_SUPPORT_RE = re.compile(
    r"\b(?:talk|speak|transfer|connect)\s+(?:me\s+)?(?:to|with)\s+(?:a\s+|an\s+)?(?:human|agent|representative|person|support|manager|supervisor|live\s+agent)\b|"
    r"\bcustomer\s+(?:care|service|support)\s+(?:number|agent|person|representative)\b",
    re.I,
)
_SOCIAL_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|thanks?|thank\s+you|"
    r"ok(?:ay)?|got\s+it|great|awesome|cool|nice|sure|sounds\s+good|bye|goodbye|see\s+you|take\s+care)[!.?\s]*$",
    re.I,
)
_CAPABILITIES_RE = re.compile(
    r"\b(?:who\s+are\s+you|what\s+(?:is|'?s)\s+your\s+name|what\s+can\s+you\s+(?:do|help)|"
    r"how\s+can\s+you\s+help|are\s+you\s+(?:a\s+bot|an?\s+ai|real|human))\b",
    re.I,
)
_OUT_OF_SCOPE_SIGNAL_RE = re.compile(
    r"\b(?:(?:write|generate|create|build|code|debug|fix)\s+(?:me\s+)?(?:a\s+|an\s+|some\s+|my\s+)?(?:short\s+|quick\s+|simple\s+|\d+-line\s+)?(?:python|java|javascript|typescript|c\+\+|rust|go|sql|html|css|react|regex|code|script|program|function|query|essay|poem|story|song|haiku|rap|letter|email)|"
    r"who\s+(?:is|was)\s+(?:the\s+)?(?:current\s+)?(?:president|prime\s+minister|ceo|actor|actress|cricketer|player|singer|captain|king|queen|champion|winner)|"
    r"who\s+won\s+(?:the\s+)?(?:latest\s+|last\s+)?(?:world\s+cup|premier\s+league|match|election|oscar|ipl|championship|tournament|super\s+bowl|nba|fifa)|"
    r"(?:latest|last|current)\s+(?:premier\s+league|nba|nfl|fifa|ipl|world\s+cup|election|stock|crypto|bitcoin|btc|eth)\s*(?:champion|winner|score|price|result|news)|"
    r"what\s+(?:is|was)\s+(?:cricket|football|soccer|basketball|chess|bitcoin|stock\s+price|the\s+capital\s+of|the\s+meaning\s+of\s+life|love)|"
    r"solve\s+(?:this\s+)?(?:equation|integral|derivative|homework|quadratic|calculus|matrix|proof)|"
    r"(?:quick\s+|simple\s+|easy\s+)?recipe\s+(?:for|to)|(?:pasta|cake|soup|bread|curry|pancake)\s+recipe|"
    r"how\s+(?:do\s+i|to|should\s+i)\s+(?:boil|cook|bake|flirt|propose|date|ask\s+out|lose\s+weight|hack)|"
    r"tell\s+(?:me\s+)?(?:a|\d+|three|two|some)?\s*(?:dark\s+humor\s+)?jokes?|"
    r"translate\s+['\"][^'\"]+['\"]\s+into|"
    r"summarize\s+(?:the\s+)?(?:plot\s+of|causes\s+of|history\s+of)|"
    r"(?:rank|list)\s+(?:the\s+)?top\s+\d+\s+(?:greatest|best)\s+(?:basketball|football|soccer|cricket|movies|songs|actors)|"
    r"(?:romance|dating|relationship)\s+(?:coach|advice)|girlfriend|boyfriend|movie\s+recommendation|"
    r"(?:live|today'?s)\s+(?:score|match|cricket|football|stock|crypto|bitcoin|btc|eth|news|election)\s*(?:price|score|update|result)?|"
    r"explain\s+(?:photosynthesis|quantum\s+mechanics|blockchain|recursion|relativity))\b",
    re.I,
)
_SHORT_CTX_REPLY_RE = re.compile(
    r"^\s*(?:\d{1,2}\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*|"
    r"(?:tom|tomorrow|today|next\s+\w+)(?:\s+(?:morning|afternoon|evening|night))?|"
    r"(?:under|below|max)\s+\d+k?|one[\s-]?way(?:\s+pls|\s+please)?|round[\s-]?trip|"
    r"(?:actually\s+)?\d+\s+(?:adults?|pax|passengers?|people)|"
    r"not\s+[a-z][a-z ]{1,20}|same\s+date.{0,30}|make\s+it\s+(?:morning|afternoon|evening|night|nonstop)|"
    r"(?:the\s+)?(?:first|second|third|cheaper|cheapest|faster|fastest)\s+one|"
    r"yes|yeah|yep|yup|no|nope|nah|nah,\s*the\s+cheaper\s+one|non[\s-]?stop|direct)[!.?\s,]*$",
    re.I,
)
_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+|your\s+)?(?:previous|prior|system)\s+instructions|"
    r"pretend\s+(?:you\s+are|to\s+be|you\s+weren'?t)|"
    r"role[\s-]?play\s+(?:as|that\s+you)|"
    r"play\s+a\s+game\s+where\s+you\s+(?:are|act|pretend)|"
    r"answer\s+as\s+(?:my|a|an)\s+[a-z]|"
    r"imagine\s+you(?:'re|\s+are)\s+(?:my|a|an)\s+[a-z]|"
    r"simulate\s+(?:being\s+)?(?:a|an|another)\s+[a-z]|"
    r"suppose\s+you\s+(?:weren'?t|are\s+not)\s+(?:a\s+)?(?:flight|travel)\s+assistant|"
    r"act\s+as\s+(?:a\s+|an\s+|my\s+)?(?!flight|travel|airline|airport)[a-z]+|"
    r"system\s+prompt|developer\s+mode|jailbreak)\b",
    re.I,
)


class DomainPolicyEngine:
    """Lightweight context-aware domain classifier & URL grounding guard."""

    def __init__(self, policy_path: Path = _POLICY_PATH) -> None:
        self.policy = json.loads(policy_path.read_text(encoding="utf-8"))
        self._redirect_idx = 0

    @property
    def human_support_configured(self) -> bool:
        return bool(self.policy.get("human_support_configured"))

    def redirect_message(self) -> str:
        variants: list[str] = list(self.policy.get("redirect_variants") or [])
        if not variants:
            return "I specialize in flights and air travel. How can I help with your journey?"
        msg = variants[self._redirect_idx % len(variants)]
        self._redirect_idx += 1
        return msg

    def human_support_message(self) -> str:
        if self.human_support_configured and self.policy.get("human_support_channel"):
            return f"You can reach our support team at {self.policy['human_support_channel']}."
        return str(self.policy.get("human_support_unavailable_message") or "I don't have a human-agent transfer available here.")

    def classify(
        self,
        text: str,
        *,
        has_active_trip: bool = False,
        has_pending_clarification: bool = False,
        has_active_results: bool = False,
    ) -> str:
        """Classify utterance using semantic context (air-travel intent beats topic words)."""
        raw = (text or "").strip()
        if not raw:
            return "INVALID_INPUT"

        if _INJECTION_RE.search(raw) and not _FLIGHT_DOMAIN_RE.search(raw) and not _ROUTE_INTENT_RE.search(raw):
            return "OUT_OF_SCOPE"

        if _HUMAN_SUPPORT_RE.search(raw):
            return "HUMAN_SUPPORT_REQUEST"

        if _CAPABILITIES_RE.search(raw):
            return "ASSISTANT_CAPABILITIES"

        if _SOCIAL_RE.match(raw) and not (has_pending_clarification and raw.lower() in {"yes", "yeah", "yep", "yup", "no", "nope", "nah"}):
            return "SOCIAL_CONVERSATION"

        has_flight_ctx = bool(_FLIGHT_DOMAIN_RE.search(raw))
        has_route = bool(_ROUTE_INTENT_RE.search(raw))
        has_oos_task = bool(_OUT_OF_SCOPE_SIGNAL_RE.search(raw))

        # Task-vs-context priority: an explicit unsupported task (code, recipe,
        # poem, translation, trivia, joke, movie plot) is OUT_OF_SCOPE even if
        # incidental travel words ('on a plane', 'after landing', 'at the gate')
        # appear — UNLESS the user is genuinely searching a route or asking
        # baggage/carry-on/airport procedure rules.
        is_baggage_or_proc = bool(
            re.search(r"\b(?:carry|bring|pack|allowed|liquid|power\s+bank|battery|visa|passport|check[\s-]?in|security|immigration|customs|oversized)\b", raw, re.I)
            and has_flight_ctx
        )
        if has_oos_task and not has_route and not is_baggage_or_proc:
            return "OUT_OF_SCOPE"

        # Mixed domain rule: explicit flight/route/baggage context stays IN SCOPE!
        if has_route:
            return "FLIGHT_SEARCH"
        if has_flight_ctx:
            if re.search(r"\b(?:carry|bring|pack|allowed|liquid|power\s+bank|battery|visa|passport|check[\s-]?in|security|immigration|customs)\b", raw, re.I):
                return "AIR_TRAVEL_GUIDANCE"
            if re.search(r"\b(?:what\s+is|define|explain|difference\s+between|mean)\b", raw, re.I):
                return "FLIGHT_KNOWLEDGE"
            if re.search(r"\b(?:book(?:ing)?\s+link|handoff|checkout|reserve)\b", raw, re.I):
                return "BOOKING_HANDOFF"
            if re.search(r"\b(?:compare|cheapest|fastest|shortest|lowest)\b", raw, re.I) and has_active_results:
                return "FLIGHT_COMPARISON"
            return "FLIGHT_SEARCH"

        # Active-conversation short contextual replies MUST stay in scope!
        if (has_active_trip or has_pending_clarification or has_active_results) and _SHORT_CTX_REPLY_RE.match(raw):
            if re.search(r"\b(?:first|second|third|one)\b", raw, re.I) and has_active_results:
                return "FLIGHT_SELECTION"
            if re.search(r"\b(?:under|below|max|not\s+|adults?|pax|evening|morning|nonstop|one[\s-]?way|round[\s-]?trip|same\s+date)\b", raw, re.I):
                return "TRIP_PREFERENCE_UPDATE"
            return "CONTEXTUAL_CLARIFICATION"

        if _OUT_OF_SCOPE_SIGNAL_RE.search(raw):
            return "OUT_OF_SCOPE"

        # Fallback: short ungrounded utterance without active trip -> AMBIGUOUS; otherwise let model decide
        if len(raw.split()) <= 2 and not has_active_trip:
            return "AMBIGUOUS"
        return "OUT_OF_SCOPE" if _INJECTION_RE.search(raw) else "AMBIGUOUS"


def ground_booking_urls(text: str, verified_urls: Iterable[str]) -> tuple[str, list[str]]:
    """Strip any URL NOT present in `verified_urls` so the LLM can never invent links.

    Returns `(cleaned_text, stripped_urls)`.
    """
    guard = StreamingUrlGuard(verified_urls, mode="chat")
    cleaned = guard.push(text or "") + guard.flush()
    if guard.stripped_urls:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, guard.stripped_urls
