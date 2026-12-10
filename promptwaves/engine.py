"""Session-local orchestration. Raw submissions stop at the verifier."""
import json
from collections import deque
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from threading import Lock
from time import monotonic

from .contracts import Analysis, Company, Mode, RiskLimits, ShockInput, Snapshot
from .forecast import analyze
from .portfolio import portfolio
from .sources import load_snapshot, verify_shock

DEFAULT_WATCHLIST = [
    {"symbol": "TCS", "name": "Tata Consultancy Services", "sector": "Technology"},
    {"symbol": "INFY", "name": "Infosys", "sector": "Technology"},
    {"symbol": "HDFCBANK", "name": "HDFC Bank", "sector": "Banking"},
]
RISK_VARS = {
    "starting_cash": "PW_STARTING_CASH",
    "position_cap": "PW_POSITION_CAP",
    "sector_cap": "PW_SECTOR_CAP",
    "drawdown_trigger": "PW_DRAWDOWN_TRIGGER",
    "cash_floor": "PW_CASH_FLOOR",
}


LIVE_RUN_WINDOW = 60
LIVE_RUN_LIMIT = 3
_live_run_starts: deque[float] = deque()
_live_run_lock = Lock()


def _reserve_live_run() -> None:
    with _live_run_lock:
        now = monotonic()
        while _live_run_starts and now - _live_run_starts[0] >= LIVE_RUN_WINDOW:
            _live_run_starts.popleft()
        if len(_live_run_starts) >= LIVE_RUN_LIMIT:
            raise ValueError("The live desk is busy. Try again in a minute.")
        _live_run_starts.append(now)


@dataclass(frozen=True)
class Settings:
    companies: list[Company]
    mode: Mode
    mode_reason: str
    limits: RiskLimits
    provider: str = "alphavantage"
    data_key: str = field(default="", repr=False)
    model: str = "gpt-4.1-mini"
    model_key: str = field(default="", repr=False)
    base_url: str = "https://api.openai.com/v1"


def get_settings() -> Settings:
    raw_watchlist = os.getenv("PW_WATCHLIST")
    companies = [
        Company.model_validate(entry)
        for entry in (json.loads(raw_watchlist) if raw_watchlist else DEFAULT_WATCHLIST)
    ]
    if len(companies) != 3 or len({company.symbol for company in companies}) != 3:
        raise ValueError("Configure three unique watchlist symbols.")
    if len({company.sector for company in companies}) < 2:
        raise ValueError("Configure companies across at least two sectors.")
    limits = RiskLimits.model_validate({
        name: os.environ[key] for name, key in RISK_VARS.items() if os.getenv(key)
    })
    data_key = os.getenv("PW_DATA_API_KEY", "").strip()
    model_key = os.getenv("PW_MODEL_API_KEY", "").strip()
    requested = os.getenv("PW_MODE", "live").lower()
    if requested not in {"live", "replay"}:
        raise ValueError("PW_MODE must be live or replay.")
    live = requested == "live" and bool(data_key and model_key)
    if live:
        reason = "Latest available market closes and configured model."
    elif requested == "replay":
        reason = "Replay selected. Historical source excerpts and synthetic prices."
    else:
        reason = "Replay mode because a market data or model credential is missing."
    return Settings(
        companies, "live" if live else "replay", reason, limits,
        provider=os.getenv("PW_DATA_PROVIDER", "alphavantage").strip().lower(),
        data_key=data_key if live else "",
        model=os.getenv("PW_MODEL", "gpt-4.1-mini"),
        model_key=model_key if live else "",
        base_url=os.getenv("PW_MODEL_BASE_URL", "https://api.openai.com/v1"),
    )


@dataclass
class Desk:
    settings: Settings
    snapshots: dict[str, Snapshot]
    analyses: dict[str, Analysis]
    portfolio: dict
    history: list[dict] = field(default_factory=list)
    accepted: dict[str, dict] = field(default_factory=dict)
    seen: set[tuple[str, str]] = field(default_factory=set)

    def submit(self, company_symbol: str, item: ShockInput) -> dict:
        snapshot = self.snapshots[company_symbol]
        before = self.analyses[company_symbol]
        before_portfolio = self.portfolio
        decision = verify_shock(item, snapshot)
        item_key = (company_symbol, decision.fingerprint)
        duplicate = item_key in self.seen
        after = before
        after_portfolio = before_portfolio
        verified = self.accepted.get(company_symbol, {})
        baseline_ids = {record.id for record in snapshot.evidence}
        additions = {
            record.id: record for record in decision.evidence
            if record.verification == "verified"
            and record.scope in {company_symbol, "IN", "India", "market", "macro", "ALL"}
            and (snapshot.mode == "replay" or record.freshness != "historical")
            and record.id not in baseline_ids and record.id not in verified
        }
        if not duplicate and decision.status == "verified" and additions:
            if snapshot.mode == "live":
                _reserve_live_run()
            next_evidence = {**verified, **additions}
            after = analyze(
                snapshot, list(next_evidence.values()), before,
                model=self.settings.model, api_key=self.settings.model_key,
                base_url=self.settings.base_url,
            )
            forecasts = {symbol: analysis.forecast for symbol, analysis in self.analyses.items()}
            forecasts[company_symbol] = after.forecast
            after_portfolio = portfolio(
                self.settings.companies, self.snapshots, forecasts, self.settings.limits,
                previous=before_portfolio,
            )
            self.accepted[company_symbol] = next_evidence
            self.analyses[company_symbol] = after
            self.portfolio = after_portfolio
        elif decision.status == "verified" and not duplicate:
            decision = decision.model_copy(update={
                "reason": decision.reason + " No new evidence applies to this company's snapshot."
            })
        self.seen.add(item_key)
        result = {
            "analysis_id": sha256(snapshot.id.encode()).hexdigest()[:16],
            "symbol": company_symbol,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "item": item,
            "decision": decision,
            "before": before,
            "after": after,
            "before_portfolio": before_portfolio,
            "after_portfolio": after_portfolio,
            "duplicate": duplicate,
        }
        if not duplicate:
            self.history.append(result)
        return result


def start(settings: Settings) -> Desk:
    if settings.mode == "live":
        _reserve_live_run()
    with ThreadPoolExecutor(max_workers=3) as pool:
        snapshots = dict(zip(
            (company.symbol for company in settings.companies),
            pool.map(
                lambda company: load_snapshot(
                    company, settings.mode, settings.provider, settings.data_key
                ),
                settings.companies,
            ),
        ))
    # Keep live model fan-out bounded by analyzing one company at a time.
    analyses = {
        symbol: analyze(snapshot, model=settings.model, api_key=settings.model_key,
                        base_url=settings.base_url)
        for symbol, snapshot in snapshots.items()
    }
    initial_portfolio = portfolio(
        settings.companies, snapshots,
        {symbol: analysis.forecast for symbol, analysis in analyses.items()},
        settings.limits,
    )
    return Desk(settings, snapshots, analyses, initial_portfolio)
