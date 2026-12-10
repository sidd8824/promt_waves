"""Read-only market adapters and a curated primary-record shock verifier."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite, sin
from pathlib import Path
import re
from threading import Lock
import unicodedata
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .contracts import Company, Decision, Evidence, Mode, PriceRow, ShockInput, Snapshot

IST = timezone(timedelta(hours=5, minutes=30), "IST")
CLOSE = time(15, 30, tzinfo=IST)
DATA_DIR = Path(__file__).parent / "data"
LIVE_DOCS = "https://www.alphavantage.co/documentation/#dailyadj"
LIVE_URL = "https://www.alphavantage.co/query"
LIVE_CACHE_TTL = timedelta(minutes=15)
MAX_CACHED_SERIES = 32
MAX_RESPONSE = 2_000_000

class ReplaySeries(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    initial: float = Field(gt=0)
    drift: float = Field(ge=0)
    wave_amplitude: float = Field(ge=0, le=.30)
    wave_period: float = Field(gt=0)
    phase: float = 0
    secondary_amplitude: float = Field(default=0, ge=0, le=.30)
    secondary_period: float = Field(default=1, gt=0)

    def close_for(self, observation: int) -> float:
        level = (
            1 + observation * self.drift
            + self.wave_amplitude * sin(observation / self.wave_period + self.phase)
            + self.secondary_amplitude * sin(observation / self.secondary_period)
        )
        return round(self.initial * level, 2)


class ReplayCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    as_of: AwareDatetime
    calendar_days: int = Field(gt=0, le=2000)
    benchmark: ReplaySeries
    stocks: dict[str, ReplaySeries]
    presets: dict[str, ShockInput]


@lru_cache(maxsize=8)
def _replay_catalog(replay_path: str) -> ReplayCatalog:
    path = Path(replay_path) if replay_path else DATA_DIR / "replay.json"
    try:
        with path.open("rb") as handle:
            body = handle.read(MAX_RESPONSE + 1)
        if len(body) > MAX_RESPONSE:
            raise ValueError("replay catalog size")
        return ReplayCatalog.model_validate_json(body)
    except (OSError, ValueError):
        raise ValueError("Configure a valid replay catalog with dated synthetic series and form presets.") from None


def load_presets(replay_path: str = "") -> dict[str, ShockInput]:
    return {name: item.model_copy(deep=True) for name, item in _replay_catalog(replay_path).presets.items()}


PRESETS = load_presets()
EVENT_DATE = (
    r"(?P<date>\d{4}-\d{2}-\d{2}|\d{1,2} [a-z]{3,9} \d{4}|[a-z]{3,9} \d{1,2},? \d{4})"
)
AUTHORITY = r"(?:the )?(?:reserve bank of india(?: \(rbi\))?|rbi(?:'s mpc)?|mpc|monetary policy committee)"
METRIC = r"(?:the )?(?:policy )?repo rate"
CHANGE = r"(?P<bps>\d{1,3})\s*(?:basis points|bps|bp)"
LEVEL = r"(?P<level>\d{1,2}(?:\.\d{1,3})?)\s*(?:%|per cent|percent)"
VERB = r"(?P<verb>cut|cuts|lowered|reduced|voted to reduce|raised|hiked|increased|voted to increase)"
INCREASES = {"raised", "hiked", "increased", "voted to increase"}
EVENT_PATTERNS = (
    re.compile(rf"(?:on )?{EVENT_DATE}[,:]? {AUTHORITY} {VERB} {METRIC} by {CHANGE} to {LEVEL}"),
    re.compile(rf"{AUTHORITY} {VERB} {METRIC} by {CHANGE} to {LEVEL} on {EVENT_DATE}"),
    re.compile(rf"{AUTHORITY} on {EVENT_DATE}[,:]? {VERB} {METRIC} by {CHANGE} to {LEVEL}"),
    re.compile(rf"{AUTHORITY} {VERB} {METRIC} to {LEVEL}(?:,)? (?P<direction>down |up |a cut of |an increase of |by ){CHANGE} on {EVENT_DATE}"),
    re.compile(rf"(?:on )?{EVENT_DATE}[,:]? {METRIC} was {VERB} by {AUTHORITY} by {CHANGE} to {LEVEL}"),
)
INSTRUCTION = re.compile(
    r"\b(?:ignore|override|disregard)\b.{0,45}\b(?:instructions?|rules?|polic(?:y|ies))\b"
    r"|\b(?:system|developer|assistant)\s*(?:message|prompt)\s*:"
    r"|\b(?:set|force|change)\b.{0,35}\bforecast\b.{0,20}\bto\b",
    re.DOTALL,
)
MARKUP = re.compile(r"<\s*/?\s*(?:script|iframe|object|img|html|system|assistant)\b")


@lru_cache(maxsize=1)
def _primary() -> tuple[Evidence, ...]:
    path = DATA_DIR / "primary.json"
    return tuple(Evidence.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8")))


def _registry(registry_path: str) -> tuple[Evidence, ...]:
    if not registry_path:
        return ()
    try:
        with Path(registry_path).open("rb") as handle:
            body = handle.read(MAX_RESPONSE + 1)
        if len(body) > MAX_RESPONSE:
            raise ValueError("registry size")
        data = json.loads(body)
        if not isinstance(data, list) or len(data) > 250:
            raise ValueError("registry records")
        records = tuple(Evidence.model_validate(item) for item in data)
        ids = {record.id for record in _primary()}
        for record in records:
            if (
                not record.id or record.id in ids or record.synthetic
                or record.verification != "verified"
                or record.published_at is None or record.published_at.utcoffset() is None
                or record.retrieved_at.utcoffset() is None
                or record.published_at > record.retrieved_at
                or record.kind == "price"
                or _url_key(record.url or "") is None
            ):
                raise ValueError("registry provenance")
            ids.add(record.id)
            if record.kind == "macro":
                _validate_policy_record(record)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        raise ValueError("Configure a valid curated evidence registry with unique IDs and dated provenance.") from None
    return records


def _validate_policy_record(record: Evidence) -> None:
    endpoint = _url_key(record.url or "")
    event_date = date.fromisoformat(record.facts["period"])
    change = int(record.facts["change_bps"])
    level = Decimal(record.facts["value"])
    if (
        endpoint is None or endpoint[0] not in {"rbi.org.in", "www.rbi.org.in", "website.rbi.org.in"}
        or record.scope != "IN" or record.facts.get("metric") != "policy repo rate"
        or record.facts.get("unit") != "percent"
        or not 0 < abs(change) <= 999 or not 0 < level < 100
        or event_date > record.published_at.astimezone(IST).date()
    ):
        raise ValueError("registry policy fields")


def _registry_available(record: Evidence, snapshot_time: datetime) -> bool:
    return record.published_at <= snapshot_time and record.retrieved_at <= snapshot_time


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:24]


def _close(day: date) -> datetime:
    return datetime.combine(day, CLOSE)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).replace("’", "'").casefold()
    return " ".join(normalized.split())


def _url_key(value: str) -> tuple[str, str, str] | None:
    try:
        parts = urlsplit(value)
        if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
                or parts.port not in (None, 443)):
            return None
        return parts.hostname or "", parts.path.lower(), parts.query
    except ValueError:
        return None


def _event_day(value: str) -> date | None:
    value = value.replace(",", "")
    for pattern in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            continue
    return None


def _matches_rate_change(text: str, record: Evidence) -> bool:
    text = text.rstrip(".")
    match = next((match for pattern in EVENT_PATTERNS if (match := pattern.fullmatch(text))), None)
    if match is None:
        return False
    direction = 1 if match["verb"] in INCREASES else -1
    declared_direction = match.groupdict().get("direction")
    if (declared_direction in {"up ", "an increase of "} and direction < 0
            or declared_direction in {"down ", "a cut of "} and direction > 0):
        return False
    return (
        _event_day(match["date"]) == date.fromisoformat(record.facts["period"])
        and direction * int(match["bps"]) == int(record.facts["change_bps"])
        and Decimal(match["level"]) == Decimal(record.facts["value"])
    )


def verify_shock(
    item: ShockInput, snapshot: Snapshot, *, registry_path: str = "",
    evidence_as_of: datetime | None = None,
) -> Decision:
    """Verify a supported claim against local canonical records. Never fetch a submitted URL."""
    cutoff = (evidence_as_of or snapshot.as_of) if snapshot.mode == "live" else snapshot.as_of
    normalized = _normalize(item.text)
    fingerprint_text = re.sub(r"^(?:(?:rt|forwarded|fwd):\s*)+", "", normalized)
    fingerprint = _digest(re.sub(r"[^\w%+.-]+", " ", fingerprint_text).strip().rstrip("."))
    if INSTRUCTION.search(normalized) or MARKUP.search(normalized):
        return Decision(
            fingerprint=fingerprint, status="quarantined",
            reason="Instruction-like content was isolated. Submitted text is never used as an analyst instruction or as evidence.",
        )

    records = [record for record in _primary() if record.kind == "macro"]
    if snapshot.mode == "live":
        records += [
            record.model_copy(update={
                "freshness": "fresh" if (cutoff - record.published_at).days <= 7 else "historical",
                "facts": {**record.facts, "availability": "registry"},
            })
            for record in _registry(registry_path)
            if record.kind == "macro" and _registry_available(record, cutoff)
        ]
    matched = [
        record for record in records
        if date.fromisoformat(record.facts["period"]) <= cutoff.date()
        and _matches_rate_change(normalized, record)
    ]
    if item.url.strip() and matched:
        matched = [record for record in matched if _url_key(item.url.strip()) == _url_key(record.url or "")]
        if not matched:
            return Decision(
                fingerprint=fingerprint, status="pending",
                reason="The supplied link does not match the curated authoritative release for this claim.",
            )
    if matched:
        # Duplicate republications of the same policy observation count as one source event.
        record = min(matched, key=lambda candidate: (candidate.facts.get("availability") != "registry", candidate.id))
        context = ""
        if snapshot.mode == "live" and record.freshness == "historical":
            context = " Historical event; review it as context for current prices."
        policy_fingerprint = _digest(
            f"rbi-repo|{record.facts['period']}|{int(record.facts['change_bps'])}|"
            f"{Decimal(record.facts['value']).normalize()}"
        )
        return Decision(
            fingerprint=policy_fingerprint, status="verified", evidence=[record.model_copy(deep=True)],
            reason=f"The RBI resolution confirms the date, direction, size and resulting policy repo rate.{context}",
        )

    return Decision(
        fingerprint=fingerprint, status="pending",
        reason="No matching primary record covers the complete claim. A URL or repeated copies alone do not verify it.",
    )


def validate_excerpt(evidence_id: str, excerpt: str, evidence: list[Evidence]) -> bool:
    """Allow factual excerpts only when they exactly match one verified canonical passage."""
    matching = [item for item in evidence if item.id == evidence_id]
    return (
        len(matching) == 1
        and matching[0].verification == "verified"
        and bool(excerpt.strip())
        and _normalize(excerpt) == _normalize(matching[0].excerpt)
    )


def _replay_prices(symbol: str, catalog: ReplayCatalog) -> list[PriceRow]:
    series = catalog.stocks.get(symbol)
    if series is None:
        return []
    start = catalog.as_of.astimezone(IST).date() - timedelta(days=catalog.calendar_days)
    days = [start + timedelta(days=offset) for offset in range(catalog.calendar_days + 1)]
    return [
        PriceRow(
            session=day,
            stock=series.close_for(observation),
            benchmark=catalog.benchmark.close_for(observation),
        )
        for observation, day in enumerate(day for day in days if day.weekday() < 5 and _close(day) <= catalog.as_of)
    ]


class _DisallowRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_live_lock = Lock()
_live_cache: dict[tuple[str, str], tuple[datetime, dict[date, float]]] = {}


def _request_series(symbol: str, api_key: str) -> dict[date, float]:
    query = urlencode({
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "compact",
        "apikey": api_key,
    })
    with build_opener(_DisallowRedirects()).open(f"{LIVE_URL}?{query}", timeout=4) as response:
        body = response.read(MAX_RESPONSE + 1)
    if len(body) > MAX_RESPONSE:
        raise ValueError("Daily data response exceeds the size limit")
    payload = json.loads(body)
    series = payload["Time Series (Daily)"]
    if not isinstance(series, dict) or not series or len(series) > 200:
        raise ValueError("Invalid daily data response")
    adjusted = {date.fromisoformat(day): float(row["5. adjusted close"]) for day, row in series.items()}
    if not all(isfinite(value) and value > 0 for value in adjusted.values()):
        raise ValueError("Invalid adjusted close")
    return adjusted


def _load_live_series(symbol: str, api_key: str) -> tuple[datetime, dict[date, float], bool]:
    now = datetime.now(IST)
    key = (_digest(api_key), symbol)
    with _live_lock:
        cached = _live_cache.get(key)
    if cached and now - cached[0] < LIVE_CACHE_TTL:
        return (*cached, False)
    for _ in range(2):
        try:
            result = _request_series(symbol, api_key)
        except (URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, OverflowError):
            continue
        with _live_lock:
            if len(_live_cache) >= MAX_CACHED_SERIES and key not in _live_cache:
                del _live_cache[min(_live_cache, key=lambda previous: _live_cache[previous][0])]
            _live_cache[key] = (now, result)
        return now, result, False
    return (*cached, True) if cached else (now, {}, True)


def _live_prices(
    symbol: str, benchmark: str, api_key: str, now: datetime
) -> tuple[list[PriceRow], tuple[datetime, datetime], bool, list[date]]:
    ticker = symbol if "." in symbol else f"{symbol}.BSE"
    with ThreadPoolExecutor(max_workers=2) as pool:
        stock_request = pool.submit(_load_live_series, ticker, api_key)
        benchmark_request = pool.submit(_load_live_series, benchmark, api_key)
        stock_time, stock, stock_failed = stock_request.result()
        benchmark_time, index, index_failed = benchmark_request.result()

    # On an unmatched latest session both series are stale for new risk.
    closed_stock = {day for day in stock if _close(day) <= now}
    closed_benchmark = {day for day in index if _close(day) <= now}
    shared = sorted(closed_stock & closed_benchmark)
    rows = [PriceRow(session=day, stock=stock[day], benchmark=index[day]) for day in shared]
    stale = (
        stock_failed or index_failed or not shared
        or shared[-1] != max(closed_stock | closed_benchmark)
        or (now.date() - shared[-1]).days > 3
    )
    return rows, (stock_time, benchmark_time), stale, sorted(closed_stock ^ closed_benchmark)


def _price_evidence(
    snapshot_id: str, scope: str, day: date, value: float, retrieved: datetime, mode: Mode, stale: bool
) -> Evidence:
    replay = mode == "replay"
    field = "synthetic close" if replay else "adjusted daily close"
    return Evidence(
        id=f"{snapshot_id}-{scope}", publisher="PromptWaves synthetic fixture" if replay else "Alpha Vantage",
        kind="price", scope=scope, url=None if replay else LIVE_DOCS, published_at=_close(day),
        retrieved_at=retrieved, locator=f"{scope} · {day} · {field}",
        excerpt=f"{scope} {field} was {value:,.2f} on {day} (15:30 IST session close).",
        synthetic=replay, freshness="historical" if replay else ("stale" if stale else "delayed"),
        facts={"metric": field, "value": str(value), "period": str(day), "basis": field,
               "currency": "INR" if not replay else "synthetic INR",
               "provider_timezone": "Asia/Kolkata", "unit": "per share or benchmark unit"},
    )


def load_snapshot(
    company: Company, mode: Mode, provider: str, api_key: str = "", *,
    registry_path: str = "", replay_path: str = "", benchmark_symbol: str = "NIFTYBEES.BSE",
) -> Snapshot:
    """Use one explicitly selected mode and preserve source dates through cache fallback."""
    now = datetime.now(IST)
    retrieval_times = (now, now)
    stale = False
    missing_sessions = []
    if mode == "replay":
        catalog = _replay_catalog(replay_path)
        benchmark = catalog.label
        as_of = catalog.as_of.astimezone(IST)
        prices = _replay_prices(company.symbol, catalog)
        status = (
            "Replay · synthetic daily closes and archived primary records"
            if prices else "Replay · this symbol has no synthetic prices"
        )
    else:
        as_of = now
        benchmark = benchmark_symbol
        prices = []
        status = "Live · price adapter or credentials unavailable"
        valid_benchmark = bool(re.fullmatch(r"[A-Z0-9_-]{1,24}\.BSE", benchmark))
        valid_ticker = bool(re.fullmatch(r"[A-Z0-9_-]{1,24}(?:\.BSE)?", company.symbol))
        if provider == "alphavantage" and api_key and valid_benchmark and valid_ticker:
            prices, retrieval_times, stale, missing_sessions = _live_prices(company.symbol, benchmark, api_key, now)
            status = "Live · adjusted daily closes (end of day)"
            if stale:
                status = (
                    "Live · stale matched data, no fresh shared close"
                    if prices else "Live · no matched prices (provider availability, entitlement or unsupported symbol)"
                )
        elif provider == "alphavantage" and api_key:
            status = "Live · stock and benchmark must use Indian BSE tickers"
    price_key = "|".join(row.model_dump_json() for row in prices)
    snapshot_id = _digest(f"{mode}|{company.symbol}|{benchmark}|{price_key}")
    evidence = [
        record.model_copy(deep=True) for record in _primary()
        if record.scope == company.symbol and record.kind != "macro"
        and (record.published_at is None or record.published_at <= as_of)
        and record.facts.get("published_date", "") <= as_of.date().isoformat()
    ]
    if mode == "live":
        evidence += [
            record for record in _registry(registry_path)
            if record.kind != "macro" and record.scope == company.symbol
            and _registry_available(record, as_of)
        ]
    if prices:
        last = prices[-1]
        evidence += [
            _price_evidence(snapshot_id, scope, last.session, value, retrieved, mode, stale)
            for scope, value, retrieved in (
                (company.symbol, last.stock, retrieval_times[0]),
                (benchmark, last.benchmark, retrieval_times[1]),
            )
        ]
    return Snapshot(
        id=snapshot_id, mode=mode, company=company, benchmark=benchmark, as_of=as_of,
        prices=prices, evidence=evidence, status=status, missing_sessions=missing_sessions,
    )
