"""Global airport and city resolution backed by the MIT-licensed `airportsdata` dataset.

All 7,900+ IATA airports in `airportsdata` are searchable worldwide.
Standard IATA metropolitan codes, common spellings/historical aliases, and major
commercial multi-airport city groups augment (never replace) the global dataset.
Every returned airport code is verified to exist in the dataset — never fabricated.
"""

from __future__ import annotations

import difflib
import json
import re
import threading
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import airportsdata

from app.flight_engine.models import AirportInfo, AirportResolutionResult

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "airports_cache.json"

_IATA_RE = re.compile(r"^[A-Z]{3}$")
_IATA_LIST_RE = re.compile(r"^[A-Z]{3}(?:\s*,\s*[A-Z]{3})+$")
_NON_COMMERCIAL_RE = re.compile(
    r"\b(air\s*base|afb|military|naval|army|heliport|helipad|seaplane|executive|ga\b|"
    r"general aviation|airfield|airstrip|flying club)\b",
    re.IGNORECASE,
)

# Standard IATA metro codes & multi-airport commercial city groups.
# Every code is verified against airportsdata at load time.
METRO_GROUPS: dict[str, tuple[str, str, list[str]]] = {
    # Key (normalized): (Canonical City Name, ISO-2 Country, Ordered commercial IATA codes)
    "lon": ("London", "GB", ["LHR", "LGW", "STN", "LTN", "LCY"]),
    "london": ("London", "GB", ["LHR", "LGW", "STN", "LTN", "LCY"]),
    "nyc": ("New York", "US", ["JFK", "LGA", "EWR"]),
    "new york": ("New York", "US", ["JFK", "LGA", "EWR"]),
    "new york city": ("New York", "US", ["JFK", "LGA", "EWR"]),
    "par": ("Paris", "FR", ["CDG", "ORY"]),
    "paris": ("Paris", "FR", ["CDG", "ORY"]),
    "tyo": ("Tokyo", "JP", ["HND", "NRT"]),
    "tokyo": ("Tokyo", "JP", ["HND", "NRT"]),
    "bkk": ("Bangkok", "TH", ["BKK", "DMK"]),
    "bangkok": ("Bangkok", "TH", ["BKK", "DMK"]),
    "sel": ("Seoul", "KR", ["ICN", "GMP"]),
    "seoul": ("Seoul", "KR", ["ICN", "GMP"]),
    "yto": ("Toronto", "CA", ["YYZ", "YTZ"]),
    "toronto": ("Toronto", "CA", ["YYZ", "YTZ"]),
    "chi": ("Chicago", "US", ["ORD", "MDW"]),
    "chicago": ("Chicago", "US", ["ORD", "MDW"]),
    "was": ("Washington, D.C.", "US", ["IAD", "DCA", "BWI"]),
    "washington": ("Washington, D.C.", "US", ["IAD", "DCA", "BWI"]),
    "washington dc": ("Washington, D.C.", "US", ["IAD", "DCA", "BWI"]),
    "del": ("New Delhi", "IN", ["DEL"]),
    "delhi": ("New Delhi", "IN", ["DEL"]),
    "new delhi": ("New Delhi", "IN", ["DEL"]),
    "bom": ("Mumbai", "IN", ["BOM"]),
    "mumbai": ("Mumbai", "IN", ["BOM"]),
    "bombay": ("Mumbai", "IN", ["BOM"]),
    "blr": ("Bengaluru", "IN", ["BLR"]),
    "bengaluru": ("Bengaluru", "IN", ["BLR"]),
    "bangalore": ("Bengaluru", "IN", ["BLR"]),
    "nagpur": ("Nagpur", "IN", ["NAG"]),
    "ccu": ("Kolkata", "IN", ["CCU"]),
    "kolkata": ("Kolkata", "IN", ["CCU"]),
    "calcutta": ("Kolkata", "IN", ["CCU"]),
    "maa": ("Chennai", "IN", ["MAA"]),
    "chennai": ("Chennai", "IN", ["MAA"]),
    "madras": ("Chennai", "IN", ["MAA"]),
    "hyd": ("Hyderabad", "IN", ["HYD"]),
    "hyderabad": ("Hyderabad", "IN", ["HYD"]),
    "cok": ("Kochi", "IN", ["COK"]),
    "kochi": ("Kochi", "IN", ["COK"]),
    "cochin": ("Kochi", "IN", ["COK"]),
    "goa": ("Goa", "IN", ["GOI", "GOX"]),
    "goi": ("Goa", "IN", ["GOI"]),
    "dxb": ("Dubai", "AE", ["DXB"]),
    "dubai": ("Dubai", "AE", ["DXB", "DWC"]),
    "sin": ("Singapore", "SG", ["SIN"]),
    "singapore": ("Singapore", "SG", ["SIN"]),
    "syd": ("Sydney", "AU", ["SYD"]),
    "sydney": ("Sydney", "AU", ["SYD"]),
    "mel": ("Melbourne", "AU", ["MEL", "AVV"]),
    "melbourne": ("Melbourne", "AU", ["MEL"]),
    "lax": ("Los Angeles", "US", ["LAX"]),
    "los angeles": ("Los Angeles", "US", ["LAX"]),
    "la": ("Los Angeles", "US", ["LAX"]),
    "sfo": ("San Francisco", "US", ["SFO"]),
    "san francisco": ("San Francisco", "US", ["SFO"]),
    "mia": ("Miami", "US", ["MIA"]),
    "miami": ("Miami", "US", ["MIA"]),
    "dfw": ("Dallas", "US", ["DFW", "DAL"]),
    "dallas": ("Dallas", "US", ["DFW", "DAL"]),
    "hou": ("Houston", "US", ["IAH", "HOU"]),
    "houston": ("Houston", "US", ["IAH", "HOU"]),
    "ist": ("Istanbul", "TR", ["IST", "SAW"]),
    "istanbul": ("Istanbul", "TR", ["IST", "SAW"]),
    "mow": ("Moscow", "RU", ["SVO", "DME", "VKO"]),
    "moscow": ("Moscow", "RU", ["SVO", "DME", "VKO"]),
    "mil": ("Milan", "IT", ["MXP", "LIN", "BGY"]),
    "milan": ("Milan", "IT", ["MXP", "LIN", "BGY"]),
    "milano": ("Milan", "IT", ["MXP", "LIN", "BGY"]),
    "rom": ("Rome", "IT", ["FCO", "CIA"]),
    "rome": ("Rome", "IT", ["FCO", "CIA"]),
    "roma": ("Rome", "IT", ["FCO", "CIA"]),
    "osa": ("Osaka", "JP", ["KIX", "ITM"]),
    "osaka": ("Osaka", "JP", ["KIX", "ITM"]),
    "spk": ("Sapporo", "JP", ["CTS", "OKD"]),
    "sapporo": ("Sapporo", "JP", ["CTS", "OKD"]),
    "bjs": ("Beijing", "CN", ["PEK", "PKX"]),
    "beijing": ("Beijing", "CN", ["PEK", "PKX"]),
    "peking": ("Beijing", "CN", ["PEK", "PKX"]),
    "sha": ("Shanghai", "CN", ["PVG", "SHA"]),
    "shanghai": ("Shanghai", "CN", ["PVG", "SHA"]),
    "sto": ("Stockholm", "SE", ["ARN", "BMA"]),
    "stockholm": ("Stockholm", "SE", ["ARN", "BMA"]),
    "ber": ("Berlin", "DE", ["BER"]),
    "berlin": ("Berlin", "DE", ["BER"]),
    "sao": ("Sao Paulo", "BR", ["GRU", "CGH", "VCP"]),
    "sao paulo": ("Sao Paulo", "BR", ["GRU", "CGH", "VCP"]),
    "rio": ("Rio de Janeiro", "BR", ["GIG", "SDU"]),
    "rio de janeiro": ("Rio de Janeiro", "BR", ["GIG", "SDU"]),
    "bue": ("Buenos Aires", "AR", ["EZE", "AEP"]),
    "buenos aires": ("Buenos Aires", "AR", ["EZE", "AEP"]),
    "ymq": ("Montreal", "CA", ["YUL"]),
    "montreal": ("Montreal", "CA", ["YUL"]),
    "tpe": ("Taipei", "TW", ["TPE", "TSA"]),
    "taipei": ("Taipei", "TW", ["TPE", "TSA"]),
    "jkt": ("Jakarta", "ID", ["CGK", "HLP"]),
    "jakarta": ("Jakarta", "ID", ["CGK", "HLP"]),
    "kul": ("Kuala Lumpur", "MY", ["KUL", "SZB"]),
    "kuala lumpur": ("Kuala Lumpur", "MY", ["KUL"]),
    "mnl": ("Manila", "PH", ["MNL"]),
    "manila": ("Manila", "PH", ["MNL"]),
    "hkg": ("Hong Kong", "HK", ["HKG"]),
    "hong kong": ("Hong Kong", "HK", ["HKG"]),
    "doha": ("Doha", "QA", ["DOH"]),
    "abu dhabi": ("Abu Dhabi", "AE", ["AUH"]),
    "munich": ("Munich", "DE", ["MUC"]),
    "muenchen": ("Munich", "DE", ["MUC"]),
    "frankfurt": ("Frankfurt", "DE", ["FRA"]),
    "amsterdam": ("Amsterdam", "NL", ["AMS"]),
    "zurich": ("Zurich", "CH", ["ZRH"]),
    "zuerich": ("Zurich", "CH", ["ZRH"]),
    "vienna": ("Vienna", "AT", ["VIE"]),
    "wien": ("Vienna", "AT", ["VIE"]),
    "madrid": ("Madrid", "ES", ["MAD"]),
    "barcelona": ("Barcelona", "ES", ["BCN"]),
    "lisbon": ("Lisbon", "PT", ["LIS"]),
    "lisboa": ("Lisbon", "PT", ["LIS"]),
    "dublin": ("Dublin", "IE", ["DUB"]),
    "dub": ("Dublin", "IE", ["DUB"]),
    "austin": ("Austin", "US", ["AUS"]),
    "las vegas": ("Las Vegas", "US", ["LAS"]),
    "prague": ("Prague", "CZ", ["PRG"]),
    "praha": ("Prague", "CZ", ["PRG"]),
    "athens": ("Athens", "GR", ["ATH"]),
    "athina": ("Athens", "GR", ["ATH"]),
    "cairo": ("Cairo", "EG", ["CAI"]),
    "johannesburg": ("Johannesburg", "ZA", ["JNB"]),
    "cape town": ("Cape Town", "ZA", ["CPT"]),
    "auckland": ("Auckland", "NZ", ["AKL"]),
    "vancouver": ("Vancouver", "CA", ["YVR"]),
    "boston": ("Boston", "US", ["BOS"]),
    "seattle": ("Seattle", "US", ["SEA"]),
    "denver": ("Denver", "US", ["DEN"]),
    "atlanta": ("Atlanta", "US", ["ATL"]),
    "bali": ("Denpasar (Bali)", "ID", ["DPS"]),
    "phuket": ("Phuket", "TH", ["HKT"]),
    "chiang mai": ("Chiang Mai", "TH", ["CNX"]),
    "krabi": ("Krabi", "TH", ["KBV"]),
    "kathmandu": ("Kathmandu", "NP", ["KTM"]),
    "colombo": ("Colombo", "LK", ["CMB"]),
    "dhaka": ("Dhaka", "BD", ["DAC"]),
    "varanasi": ("Varanasi", "IN", ["VNS"]),
    "banaras": ("Varanasi", "IN", ["VNS"]),
    "benares": ("Varanasi", "IN", ["VNS"]),
    "pune": ("Pune", "IN", ["PNQ"]),
    "poona": ("Pune", "IN", ["PNQ"]),
    "ahmedabad": ("Ahmedabad", "IN", ["AMD"]),
    "jaipur": ("Jaipur", "IN", ["JAI"]),
    "lucknow": ("Lucknow", "IN", ["LKO"]),
    "thiruvananthapuram": ("Thiruvananthapuram", "IN", ["TRV"]),
    "trivandrum": ("Thiruvananthapuram", "IN", ["TRV"]),
}

# ISO country names & common aliases so country queries ask for city clarification.
COUNTRY_NAME_TO_CODE: dict[str, tuple[str, str]] = {
    "india": ("IN", "India"),
    "bharat": ("IN", "India"),
    "thailand": ("TH", "Thailand"),
    "united kingdom": ("GB", "United Kingdom"),
    "uk": ("GB", "United Kingdom"),
    "great britain": ("GB", "United Kingdom"),
    "britain": ("GB", "United Kingdom"),
    "england": ("GB", "England / UK"),
    "united states": ("US", "United States"),
    "united states of america": ("US", "United States"),
    "usa": ("US", "United States"),
    "us": ("US", "United States"),
    "america": ("US", "United States"),
    "canada": ("CA", "Canada"),
    "australia": ("AU", "Australia"),
    "japan": ("JP", "Japan"),
    "south korea": ("KR", "South Korea"),
    "korea": ("KR", "South Korea"),
    "france": ("FR", "France"),
    "germany": ("DE", "Germany"),
    "italy": ("IT", "Italy"),
    "spain": ("ES", "Spain"),
    "portugal": ("PT", "Portugal"),
    "netherlands": ("NL", "Netherlands"),
    "holland": ("NL", "Netherlands"),
    "switzerland": ("CH", "Switzerland"),
    "austria": ("AT", "Austria"),
    "sweden": ("SE", "Sweden"),
    "norway": ("NO", "Norway"),
    "denmark": ("DK", "Denmark"),
    "finland": ("FI", "Finland"),
    "romania": ("RO", "Romania"),
    "greece": ("GR", "Greece"),
    "turkey": ("TR", "Turkey"),
    "turkiye": ("TR", "Turkey"),
    "uae": ("AE", "United Arab Emirates"),
    "united arab emirates": ("AE", "United Arab Emirates"),
    "saudi arabia": ("SA", "Saudi Arabia"),
    "qatar": ("QA", "Qatar"),
    "oman": ("OM", "Oman"),
    "malaysia": ("MY", "Malaysia"),
    "indonesia": ("ID", "Indonesia"),
    "vietnam": ("VN", "Vietnam"),
    "philippines": ("PH", "Philippines"),
    "china": ("CN", "China"),
    "taiwan": ("TW", "Taiwan"),
    "sri lanka": ("LK", "Sri Lanka"),
    "nepal": ("NP", "Nepal"),
    "bangladesh": ("BD", "Bangladesh"),
    "pakistan": ("PK", "Pakistan"),
    "maldives": ("MV", "Maldives"),
    "new zealand": ("NZ", "New Zealand"),
    "brazil": ("BR", "Brazil"),
    "argentina": ("AR", "Argentina"),
    "mexico": ("MX", "Mexico"),
    "egypt": ("EG", "Egypt"),
    "south africa": ("ZA", "South Africa"),
    "kenya": ("KE", "Kenya"),
    "russia": ("RU", "Russia"),
    "poland": ("PL", "Poland"),
    "ireland": ("IE", "Ireland"),
    "belgium": ("BE", "Belgium"),
    "czech republic": ("CZ", "Czech Republic"),
    "czechia": ("CZ", "Czech Republic"),
    "hungary": ("HU", "Hungary"),
    "israel": ("IL", "Israel"),
    "jordan": ("JO", "Jordan"),
    "morocco": ("MA", "Morocco"),
    "colombia": ("CO", "Colombia"),
    "chile": ("CL", "Chile"),
    "peru": ("PE", "Peru"),
    "iceland": ("IS", "Iceland"),
}

# Preferred major hub airports to surface when asking a user to pick a city in a country.
COUNTRY_POPULAR_HUBS: dict[str, list[str]] = {
    "TH": ["BKK", "DMK", "HKT", "CNX", "KBV"],
    "IN": ["DEL", "BOM", "BLR", "MAA", "CCU", "HYD", "GOI"],
    "GB": ["LHR", "LGW", "MAN", "EDI", "BHX"],
    "US": ["JFK", "LAX", "ORD", "SFO", "MIA", "ATL", "DFW"],
    "JP": ["HND", "NRT", "KIX", "CTS", "FUK"],
    "FR": ["CDG", "ORY", "NCE", "LYS", "MRS"],
    "DE": ["FRA", "MUC", "BER", "DUS", "HAM"],
    "IT": ["FCO", "MXP", "VCE", "NAP", "BLQ"],
    "ES": ["MAD", "BCN", "PMI", "AGP", "SVQ"],
    "AU": ["SYD", "MEL", "BNE", "PER", "ADL"],
    "CA": ["YYZ", "YVR", "YUL", "YYC", "YOW"],
    "AE": ["DXB", "AUH", "SHJ"],
    "CN": ["PEK", "PKX", "PVG", "CAN", "SZX"],
    "KR": ["ICN", "GMP", "PUS", "CJU"],
    "ID": ["CGK", "DPS", "SUB", "YIA"],
    "MY": ["KUL", "PEN", "BKI", "LGK"],
    "VN": ["SGN", "HAN", "DAD"],
    "TR": ["IST", "SAW", "AYT", "ESB"],
}


def normalize_text(text: str) -> str:
    """Lowercase, strip accents, collapse punctuation/spaces for matching."""
    decomposed = unicodedata.normalize("NFKD", text.strip())
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9\s,]", " ", ascii_only)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _is_commercial_airport(info: AirportInfo) -> bool:
    return not _NON_COMMERCIAL_RE.search(info.name)


def _airport_to_dict(info: AirportInfo) -> dict[str, Any]:
    return {
        "iata": info.iata,
        "name": info.name,
        "city": info.city,
        "country": info.country,
        "timezone": info.timezone,
    }


def _to_airport_info(iata: str, raw: dict[str, Any]) -> AirportInfo:
    return AirportInfo(
        iata=iata,
        icao=raw.get("icao") or None,
        name=(raw.get("name") or "").strip(),
        city=(raw.get("city") or "").strip(),
        country=(raw.get("country") or "").strip().upper(),
        timezone=(raw.get("tz") or "").strip() or None,
        latitude=float(raw["lat"]) if raw.get("lat") is not None else None,
        longitude=float(raw["lon"]) if raw.get("lon") is not None else None,
    )


class AirportIndex:
    """Thread-safe, locally cached global airport & city resolution engine."""

    def __init__(self, cache_path: Path | None = DEFAULT_CACHE_PATH) -> None:
        self._cache_path = cache_path
        self._airports: dict[str, AirportInfo] = {}
        self._city_subd: dict[str, str] = {}
        self._by_city: dict[str, list[AirportInfo]] = {}
        self._by_country: dict[str, list[AirportInfo]] = {}
        self._by_name_norm: dict[str, list[AirportInfo]] = {}
        self._search_vocab: list[str] = []
        self._load()

    def _load(self) -> None:
        raw_map: dict[str, dict[str, Any]] | None = None

        if self._cache_path and self._cache_path.exists():
            try:
                raw_map = json.loads(self._cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw_map = None

        if not raw_map:
            raw_map = airportsdata.load("IATA")
            if self._cache_path:
                try:
                    self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                    self._cache_path.write_text(
                        json.dumps(raw_map, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except OSError:
                    pass

        for code, raw in raw_map.items():
            iata = code.strip().upper()
            if not _IATA_RE.match(iata):
                continue
            info = _to_airport_info(iata, raw)
            self._airports[iata] = info
            self._city_subd[iata] = (raw.get("subd") or "").strip()

            city_norm = normalize_text(info.city)
            if city_norm:
                self._by_city.setdefault(city_norm, []).append(info)
                # Also index comma-separated tokens such as "Arnavutkoy, Istanbul"
                if "," in city_norm:
                    for part in city_norm.split(","):
                        token = part.strip()
                        if token and len(token) >= 3:
                            self._by_city.setdefault(token, []).append(info)

            if info.country:
                self._by_country.setdefault(info.country, []).append(info)

            name_norm = normalize_text(info.name)
            if name_norm:
                self._by_name_norm.setdefault(name_norm, []).append(info)

        # Build deduplicated vocabulary for fuzzy suggestions only (never silent auto-resolve).
        vocab = set(self._by_city.keys()) | set(METRO_GROUPS.keys())
        self._search_vocab = sorted(vocab)

    @property
    def airport_count(self) -> int:
        return len(self._airports)

    def get(self, iata: str) -> AirportInfo | None:
        return self._airports.get(iata.strip().upper())

    def get_timezone(self, iata: str) -> str | None:
        info = self.get(iata)
        return info.timezone if info else None

    def _commercial_first(self, items: list[AirportInfo]) -> list[AirportInfo]:
        seen: set[str] = set()
        deduped: list[AirportInfo] = []
        for item in items:
            if item.iata not in seen:
                seen.add(item.iata)
                deduped.append(item)
        commercial = [a for a in deduped if _is_commercial_airport(a)]
        return commercial if commercial else deduped

    def _country_clarification(self, query: str, country_code: str, country_name: str) -> AirportResolutionResult:
        all_in_country = self._commercial_first(self._by_country.get(country_code, []))
        preferred_codes = COUNTRY_POPULAR_HUBS.get(country_code, [])
        candidates: list[AirportInfo] = []
        for code in preferred_codes:
            info = self._airports.get(code)
            if info and info.country == country_code:
                candidates.append(info)
        if not candidates:
            # Prefer airports whose names include "International"
            intl = [a for a in all_in_country if "international" in a.name.lower()]
            candidates = (intl or all_in_country)[:6]

        labels = [f"{a.city} ({a.iata})" for a in candidates[:5]]
        label_str = ", ".join(labels) if labels else country_name
        question = (
            f"'{query}' is a country, not a specific city or airport. "
            f"Which city or airport would you like in {country_name}? "
            f"For example: {label_str}."
        )
        return AirportResolutionResult(
            status="ambiguous",
            query=query,
            country=country_code,
            clarification_question=question,
            candidates=[_airport_to_dict(a) for a in candidates[:8]],
            notes=[f"Matched country '{country_name}' ({len(all_in_country)} airports in dataset)."],
        )

    def _resolve_metro(self, query: str, key: str) -> AirportResolutionResult | None:
        entry = METRO_GROUPS.get(key)
        if not entry:
            return None
        city_name, country_code, candidate_codes = entry
        airports = [self._airports[c] for c in candidate_codes if c in self._airports]
        if not airports:
            return None

        notes: list[str] = []
        # Note minor namesake airports in other countries without breaking primary metro resolution.
        other_hits = [
            a.iata
            for a in self._by_city.get(key, [])
            if a.country != country_code and _is_commercial_airport(a)
        ]
        if other_hits:
            preview = ", ".join(sorted(set(other_hits))[:4])
            notes.append(
                f"Also found airport(s) named '{query}' in other regions ({preview}); "
                f"pass the exact IATA code if intended."
            )

        return AirportResolutionResult(
            status="resolved",
            query=query,
            codes=[a.iata for a in airports],
            airports=airports,
            city=city_name,
            country=country_code,
            matched_alias=key if key != normalize_text(city_name) else None,
            notes=notes,
        )

    def resolve(self, query: str) -> AirportResolutionResult:
        """Resolve a city name, airport name, or IATA code(s) to verified airport(s)."""
        raw = (query or "").strip()
        if not raw:
            return AirportResolutionResult(
                status="not_found",
                query=raw,
                notes=["Empty origin or destination."],
            )

        upper = raw.upper()

        # 1. Comma-separated explicit IATA codes (e.g. "JFK,LGA,EWR" or "BKK, DMK")
        if _IATA_LIST_RE.match(upper):
            codes = [c.strip() for c in upper.split(",")]
            resolved: list[AirportInfo] = []
            missing: list[str] = []
            for code in codes:
                info = self._airports.get(code)
                if info:
                    resolved.append(info)
                else:
                    missing.append(code)
            if missing:
                return AirportResolutionResult(
                    status="not_found",
                    query=raw,
                    notes=[f"Unknown IATA airport code(s): {', '.join(missing)}."],
                )
            countries = {a.country for a in resolved}
            cities = {a.city for a in resolved}
            return AirportResolutionResult(
                status="resolved",
                query=raw,
                codes=[a.iata for a in resolved],
                airports=resolved,
                city=next(iter(cities)) if len(cities) == 1 else None,
                country=next(iter(countries)) if len(countries) == 1 else None,
            )

        norm = normalize_text(raw)

        # 2. Standard 3-letter code — check exact IATA airport code first,
        #    except country alias collisions like "USA" (otherwise matches Concord-Padgett Regional!)
        #    and metro codes like NYC/LON/PAR/TYO/SEL/YTO/CHI/WAS/MOW/MIL/ROM/OSA/BJS/SHA/STO/SAO/RIO/BUE/YMQ/JKT/BKK.
        if _IATA_RE.match(upper):
            if norm in COUNTRY_NAME_TO_CODE and upper == "USA":
                cc, cname = COUNTRY_NAME_TO_CODE[norm]
                return self._country_clarification(raw, cc, cname)
            # Prefer explicit IATA metro groups that span multiple airports (e.g. NYC, LON, BKK)
            metro_key = upper.lower()
            if metro_key in METRO_GROUPS and len(METRO_GROUPS[metro_key][2]) > 1 and (
                upper in {
                    "NYC", "LON", "PAR", "TYO", "SEL", "YTO", "CHI", "WAS",
                    "MOW", "MIL", "ROM", "OSA", "BJS", "SHA", "STO", "SAO",
                    "RIO", "BUE",
                }
                or (upper == "GOA" and raw.strip() != "GOA")
            ):
                res = self._resolve_metro(raw, metro_key)
                if res:
                    return res
            info = self._airports.get(upper)
            if info:
                return AirportResolutionResult(
                    status="resolved",
                    query=raw,
                    codes=[info.iata],
                    airports=[info],
                    city=info.city,
                    country=info.country,
                )
            # Some 3-letter codes are metro-only (no single airport with that IATA)
            metro_res = self._resolve_metro(raw, metro_key)
            if metro_res:
                return metro_res
            return AirportResolutionResult(
                status="not_found",
                query=raw,
                notes=[f"IATA code '{upper}' was not found in the global airport dataset."],
            )

        # 3. Country-name check -> ask which city the user wants
        if norm in COUNTRY_NAME_TO_CODE:
            cc, cname = COUNTRY_NAME_TO_CODE[norm]
            return self._country_clarification(raw, cc, cname)

        # 4. Known metro / multi-airport / historical spelling alias
        metro_res = self._resolve_metro(raw, norm)
        if metro_res:
            return metro_res

        # 4b. Compound "City IATA" / "City (IATA)" / "City AirportName" (e.g. "New York JFK", "Paris CDG", "Tokyo Haneda", "Seoul Incheon")
        _HUB_NICKNAMES = {
            "haneda": "HND", "narita": "NRT", "incheon": "ICN", "gimpo": "GMP",
            "heathrow": "LHR", "gatwick": "LGW", "stansted": "STN", "luton": "LTN",
            "charles de gaulle": "CDG", "roissy": "CDG", "orly": "ORY",
            "laguardia": "LGA", "newark": "EWR", "jfk": "JFK", "kennedy": "JFK",
            "ohare": "ORD", "o hare": "ORD", "midway": "MDW", "changi": "SIN",
            "suvarnabhumi": "BKK", "don mueang": "DMK", "pudong": "PVG", "hongqiao": "SHA",
            "kastrup": "CPH", "schiphol": "AMS", "barajas": "MAD", "fiumicino": "FCO",
            "ciampino": "CIA", "malpensa": "MXP", "linate": "LIN",
            "sabiha": "SAW", "ben gurion": "TLV", "chhatrapati shivaji": "BOM",
            "indira gandhi": "DEL", "kempegowda": "BLR", "mopa": "GOX", "dabolim": "GOI",
        }
        tokens = raw.replace("(", " ").replace(")", " ").split()
        if len(tokens) >= 2:
            tail = tokens[-1].strip(",.;:").upper()
            if _IATA_RE.match(tail) and tail in self._airports:
                info = self._airports[tail]
                prefix_norm = normalize_text(" ".join(tokens[:-1]))
                city_norm = normalize_text(info.city or "")
                name_norm = normalize_text(info.name or "")
                metro_hits = self._resolve_metro(" ".join(tokens[:-1]), prefix_norm)
                metro_codes = set(metro_hits.codes) if metro_hits else set()
                if (
                    prefix_norm in city_norm
                    or city_norm in prefix_norm
                    or prefix_norm in name_norm
                    or tail in metro_codes
                ):
                    return AirportResolutionResult(
                        status="resolved",
                        query=raw,
                        codes=[info.iata],
                        airports=[info],
                        city=info.city,
                        country=info.country,
                    )
            # Check well-known global hub nicknames, ensuring any prefix matches city/country/metro
            for nick, code in _HUB_NICKNAMES.items():
                if re.search(rf"\b{re.escape(nick)}\b", norm) and code in self._airports:
                    info = self._airports[code]
                    remainder = re.sub(rf"\b{re.escape(nick)}\b", " ", norm)
                    remainder = re.sub(r"\b(?:airport|international|intl|hub)\b", " ", remainder)
                    rem_norm = normalize_text(remainder)
                    if rem_norm:
                        city_norm = normalize_text(info.city or "")
                        country_norm = normalize_text(info.country or "")
                        name_norm = normalize_text(info.name or "")
                        metro_hits = self._resolve_metro(remainder, rem_norm)
                        metro_codes = set(metro_hits.codes) if metro_hits else set()
                        if not (
                            rem_norm in city_norm
                            or city_norm in rem_norm
                            or rem_norm in country_norm
                            or rem_norm in name_norm
                            or info.iata in metro_codes
                        ):
                            continue
                    return AirportResolutionResult(
                        status="resolved",
                        query=raw,
                        codes=[info.iata],
                        airports=[info],
                        city=info.city,
                        country=info.country,
                    )
            # Split "City AirportKeyword" (e.g. "Tokyo Haneda", "Seoul Incheon", "London Heathrow")
            for split_idx in range(1, len(tokens)):
                prefix = " ".join(tokens[:split_idx])
                suffix_norm = normalize_text(" ".join(tokens[split_idx:]))
                if len(suffix_norm) < 3:
                    continue
                p_norm = normalize_text(prefix)
                cand_res = self._resolve_metro(prefix, p_norm)
                cand_airports = cand_res.airports if cand_res and cand_res.airports else self._by_city.get(p_norm, [])
                if not cand_airports:
                    continue
                matched_ap = [
                    a for a in self._commercial_first(cand_airports)
                    if suffix_norm in normalize_text(a.name)
                ]
                if len(matched_ap) == 1:
                    only = matched_ap[0]
                    return AirportResolutionResult(
                        status="resolved",
                        query=raw,
                        codes=[only.iata],
                        airports=[only],
                        city=only.city,
                        country=only.country,
                    )
                if len(matched_ap) > 1:
                    intl = [a for a in matched_ap if "international" in a.name.lower()]
                    pick = intl[0] if len(intl) == 1 else matched_ap[0]
                    return AirportResolutionResult(
                        status="resolved",
                        query=raw,
                        codes=[pick.iata],
                        airports=[pick],
                        city=pick.city,
                        country=pick.country,
                    )

        # 5. Exact city match across all 7,964 global airports
        city_hits = self._commercial_first(self._by_city.get(norm, []))
        if city_hits:
            return self._finalize_multi_hits(raw, city_hits)

        # 6. Airport name match (exact or substring, e.g. "Indira Gandhi", "Heathrow", "Changi")
        if norm in self._by_name_norm:
            exact_name = self._commercial_first(self._by_name_norm[norm])
            return self._finalize_multi_hits(raw, exact_name)

        # Also handle "city, country" format (e.g. "Portland, US" or "Paris, France")
        if "," in raw:
            parts = [p.strip() for p in raw.split(",", 1)]
            city_part = normalize_text(parts[0])
            region_part = normalize_text(parts[1])
            country_code = None
            if len(region_part) == 2:
                country_code = region_part.upper()
            elif region_part in COUNTRY_NAME_TO_CODE:
                country_code = COUNTRY_NAME_TO_CODE[region_part][0]

            if city_part:
                hits = self._commercial_first(self._by_city.get(city_part, []))
                if country_code:
                    hits = [a for a in hits if a.country == country_code]
                else:
                    # Match state/province subdivision (e.g. "Portland, OR" or "Portland, Oregon")
                    hits = [
                        a
                        for a in hits
                        if normalize_text(self._city_subd.get(a.iata, "")).startswith(region_part)
                    ]
                if hits:
                    return self._finalize_multi_hits(raw, hits)

        # Substring search on airport names (only when query is sufficiently specific)
        if len(norm) >= 4:
            name_hits: list[AirportInfo] = []
            for name_norm, items in self._by_name_norm.items():
                if norm in name_norm:
                    name_hits.extend(items)
            name_hits = self._commercial_first(name_hits)
            if name_hits:
                if len(name_hits) == 1:
                    only = name_hits[0]
                    return AirportResolutionResult(
                        status="resolved",
                        query=raw,
                        codes=[only.iata],
                        airports=[only],
                        city=only.city,
                        country=only.country,
                    )
                # Keep only international airports if that narrows cleanly
                intl = [a for a in name_hits if "international" in a.name.lower()]
                if len(intl) == 1:
                    only = intl[0]
                    return AirportResolutionResult(
                        status="resolved",
                        query=raw,
                        codes=[only.iata],
                        airports=[only],
                        city=only.city,
                        country=only.country,
                    )
                return self._finalize_multi_hits(raw, intl or name_hits[:8])

        # 7. Not found — provide fuzzy suggestions WITHOUT silently auto-resolving.
        close = difflib.get_close_matches(norm, self._search_vocab, n=5, cutoff=0.72)
        suggestions: list[dict[str, Any]] = []
        for match in close:
            metro = METRO_GROUPS.get(match)
            if metro:
                for code in metro[2][:2]:
                    info = self._airports.get(code)
                    if info:
                        suggestions.append(_airport_to_dict(info))
            else:
                for info in self._commercial_first(self._by_city.get(match, []))[:2]:
                    suggestions.append(_airport_to_dict(info))

        notes = [f"Could not resolve '{raw}' to any known city or IATA airport code."]
        question = None
        if suggestions:
            seen_s: set[str] = set()
            unique_s: list[dict[str, Any]] = []
            for s in suggestions:
                if s["iata"] not in seen_s:
                    seen_s.add(s["iata"])
                    unique_s.append(s)
            suggestions = unique_s[:6]
            sample = ", ".join(f"{s['city']} ({s['iata']}, {s['country']})" for s in suggestions[:4])
            question = f"I couldn't find '{raw}'. Did you mean: {sample}?"

        return AirportResolutionResult(
            status="not_found",
            query=raw,
            candidates=suggestions,
            clarification_question=question,
            notes=notes,
        )

    def _finalize_multi_hits(
        self, raw: str, hits: list[AirportInfo]
    ) -> AirportResolutionResult:
        # Group by (country, subd) for large federal countries where identically named
        # distinct cities are common (e.g., Portland OR vs ME, Springfield MO vs IL),
        # and by country elsewhere so an airport in an adjacent province of the same
        # metro (e.g., Keflavik KEF / Reykjavik RKV) resolves cleanly together.
        _state_split_countries = {"US", "CA", "AU", "BR", "MX"}
        groups: dict[tuple[str, str], list[AirportInfo]] = {}
        for a in hits:
            subd = (
                normalize_text(self._city_subd.get(a.iata, ""))
                if a.country in _state_split_countries
                else ""
            )
            key = (a.country, subd)
            groups.setdefault(key, []).append(a)

        if len(groups) == 1:
            # All hits belong to the same metro/region.
            ordered = sorted(
                hits,
                key=lambda a: (0 if "international" in a.name.lower() else 1, a.iata),
            )
            # Limit to at most 5 airports for provider query hygiene.
            selected = ordered[:5]
            return AirportResolutionResult(
                status="resolved",
                query=raw,
                codes=[a.iata for a in selected],
                airports=selected,
                city=selected[0].city,
                country=selected[0].country,
            )

        # Multiple countries or states share this name -> ask for clarification!
        intl_first = sorted(
            hits,
            key=lambda a: (0 if "international" in a.name.lower() else 1, a.country, a.iata),
        )
        labels = [
            f"{a.city}, {self._city_subd.get(a.iata) or a.country} ({a.iata})"
            if a.country == "US" and self._city_subd.get(a.iata)
            else f"{a.city}, {a.country} ({a.iata})"
            for a in intl_first[:6]
        ]
        return AirportResolutionResult(
            status="ambiguous",
            query=raw,
            clarification_question=(
                f"'{raw}' matches airports in multiple locations. "
                f"Please specify which one you mean: {', '.join(labels)}."
            ),
            candidates=[_airport_to_dict(a) for a in intl_first[:8]],
            notes=[f"Matched {len(groups)} distinct regions for '{raw}'."],
        )

    def suggest(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Lightweight local autocomplete for city names, airport names, IATA codes & metro groups.

        Consumes ZERO external API credits. Returns international/commercial airports first.
        """
        raw = (query or "").strip()
        if len(raw) < 2:
            return []
        cap = max(1, min(20, int(limit)))
        q_up = raw.upper()
        q_norm = normalize_text(raw)
        results: list[dict[str, Any]] = []
        seen_values: set[str] = set()

        def _add(item: dict[str, Any]) -> None:
            key = str(item.get("value") or "").upper()
            if not key or key in seen_values or len(results) >= cap:
                return
            seen_values.add(key)
            results.append(item)

        # 1. Exact IATA code match first.
        if _IATA_RE.match(q_up) and q_up in self._airports:
            a = self._airports[q_up]
            _add({
                "value": a.iata,
                "label": f"{a.city} ({a.iata}) — {a.name}",
                "city": a.city,
                "country": a.country,
                "iata": a.iata,
                "is_metro": False,
            })

        # 2. Multi-airport metro groups matching prefix/substring.
        for metro_key, entry in sorted(METRO_GROUPS.items()):
            city_label, country_code, codes = entry
            if metro_key.startswith(q_norm) or (len(q_norm) >= 3 and q_norm in metro_key):
                valid_codes = [c for c in codes if c in self._airports]
                if len(valid_codes) > 1:
                    _add({
                        "value": city_label,
                        "label": f"{city_label} (All airports: {', '.join(valid_codes[:4])})",
                        "city": city_label,
                        "country": country_code,
                        "iata": valid_codes[0],
                        "codes": valid_codes,
                        "is_metro": True,
                    })

        # 3. Prefix matches on IATA, city, and airport name (commercial airports ranked first).
        exact_iata_prefix: list[AirportInfo] = []
        city_prefix: list[AirportInfo] = []
        name_match: list[AirportInfo] = []
        for iata, info in self._airports.items():
            if len(q_up) <= 3 and iata.startswith(q_up) and iata != q_up:
                exact_iata_prefix.append(info)
            elif normalize_text(info.city).startswith(q_norm):
                city_prefix.append(info)
            elif len(q_norm) >= 3 and (q_norm in normalize_text(info.name) or q_norm in normalize_text(info.city)):
                name_match.append(info)

        for bucket in (exact_iata_prefix, city_prefix, name_match):
            for a in self._commercial_first(bucket):
                _add({
                    "value": a.iata,
                    "label": f"{a.city} ({a.iata}) — {a.name}",
                    "city": a.city,
                    "country": a.country,
                    "iata": a.iata,
                    "is_metro": False,
                })
                if len(results) >= cap:
                    return results

        return results


def localize_flight_timestamp(timestamp: str | None, iata: str | None) -> str | None:
    """Convert provider timestamp ('YYYY-MM-DD HH:MM') to tz-aware ISO 8601 using airport TZ."""
    if not timestamp or not iata:
        return None
    ts = timestamp.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            naive = datetime.strptime(ts, fmt)
            break
        except ValueError:
            naive = None
    if naive is None:
        return None
    tz_name = get_airport_index().get_timezone(iata)
    if not tz_name:
        return naive.isoformat()
    try:
        aware = naive.replace(tzinfo=ZoneInfo(tz_name))
        return aware.isoformat()
    except Exception:
        return naive.isoformat()


def elapsed_minutes_between(
    departure_ts: str | None,
    departure_iata: str | None,
    arrival_ts: str | None,
    arrival_iata: str | None,
) -> int | None:
    """Compute true elapsed UTC minutes between two local airport timestamps."""
    dep_iso = localize_flight_timestamp(departure_ts, departure_iata)
    arr_iso = localize_flight_timestamp(arrival_ts, arrival_iata)
    if not dep_iso or not arr_iso:
        return None
    try:
        dep_dt = datetime.fromisoformat(dep_iso)
        arr_dt = datetime.fromisoformat(arr_iso)
        if dep_dt.tzinfo is None or arr_dt.tzinfo is None:
            return None
        delta = arr_dt.timestamp() - dep_dt.timestamp()
        minutes = int(round(delta / 60.0))
        return minutes if minutes > 0 else None
    except ValueError:
        return None


_DEFAULT_INDEX_LOCK = threading.Lock()
_DEFAULT_INDEX: AirportIndex | None = None


def get_airport_index() -> AirportIndex:
    """Return the process-wide singleton AirportIndex."""
    global _DEFAULT_INDEX
    if _DEFAULT_INDEX is None:
        with _DEFAULT_INDEX_LOCK:
            if _DEFAULT_INDEX is None:
                _DEFAULT_INDEX = AirportIndex()
    return _DEFAULT_INDEX
