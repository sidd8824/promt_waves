"""Session-local orchestration. Raw submissions stop at the verifier."""
from collections import deque
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from hashlib import sha256
from threading import Lock
from time import monotonic

from pydantic import TypeAdapter

from .contracts import Analysis, Company, Evidence, ForecastPolicy, Mode, RiskLimits, ShockInput, Snapshot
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
    "sizing_probability_floor": "PW_SIZING_PROBABILITY_FLOOR",
    "sizing_scale": "PW_SIZING_SCALE",
}


LIVE_RUN_WINDOW = 60
LIVE_RUN_LIMIT = 3
_live_run_starts: deque[float] = deque()
_live_run_lock = Lock()


def _reserve_live_run(settings: "Settings") -> None:
    with _live_run_lock:
        now = monotonic()
        while _live_run_starts and now - _live_run_starts[0] >= settings.live_run_window:
            _live_run_starts.popleft()
        if len(_live_run_starts) >= settings.live_run_limit:
            raise ValueError(f"The live desk is busy. Retry in up to {settings.live_run_window} seconds.")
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
    forecast_policy: ForecastPolicy = field(default_factory=ForecastPolicy)
    registry_path: str = ""
    replay_path: str = ""
    benchmark_symbol: str = "NIFTYBEES.BSE"
    live_run_limit: int = LIVE_RUN_LIMIT
    live_run_window: int = LIVE_RUN_WINDOW


def get_settings() -> Settings:
    raw_watchlist = os.getenv("PW_WATCHLIST")
    watchlist = TypeAdapter(list[Company])
    companies = (
        watchlist.validate_json(raw_watchlist)
        if raw_watchlist else watchlist.validate_python(DEFAULT_WATCHLIST)
    )
    if not 1 <= len(companies) <= 12 or len({company.symbol for company in companies}) != len(companies):
        raise ValueError("Configure between 1 and 12 watchlist companies with unique symbols.")
    limits = RiskLimits.model_validate({
        name: os.environ[key] for name, key in RISK_VARS.items() if os.getenv(key)
    })
    data_key = os.getenv("PW_DATA_API_KEY", "").strip()
    model_key = os.getenv("PW_MODEL_API_KEY", "").strip()
    forecast_policy = ForecastPolicy.model_validate_json(os.getenv("PW_FORECAST_POLICY") or "{}")
    live_run_limit = int(os.getenv("PW_LIVE_RUN_LIMIT", str(LIVE_RUN_LIMIT)))
    live_run_window = int(os.getenv("PW_LIVE_RUN_WINDOW_SECONDS", str(LIVE_RUN_WINDOW)))
    if not 1 <= live_run_limit <= 30 or not 1 <= live_run_window <= 3600:
        raise ValueError("Live run limits must be 1–30 runs per 1–3600 seconds.")
    requested = os.getenv("PW_MODE", "live").strip().lower()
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
        forecast_policy=forecast_policy,
        registry_path=os.getenv("PW_EVIDENCE_FILE", "").strip(),
        replay_path=os.getenv("PW_REPLAY_FILE", "").strip(),
        benchmark_symbol=os.getenv("PW_BENCHMARK_SYMBOL", "NIFTYBEES.BSE").strip().upper(),
        live_run_limit=live_run_limit,
        live_run_window=live_run_window,
    )


def _load_snapshots(settings: Settings) -> dict[str, Snapshot]:
    def load(company: Company) -> Snapshot:
        return load_snapshot(
            company, settings.mode, settings.provider, settings.data_key,
            registry_path=settings.registry_path,
            replay_path=settings.replay_path,
            benchmark_symbol=settings.benchmark_symbol,
        )

    with ThreadPoolExecutor(max_workers=min(3, len(settings.companies))) as pool:
        return {snapshot.company.symbol: snapshot for snapshot in pool.map(load, settings.companies)}


def _scenario_applies(
    record: Evidence, snapshot: Snapshot, settings: Settings, evidence_as_of: datetime,
) -> bool:
    if record.verification != "verified" or record.scope not in {snapshot.company.symbol, "IN"}:
        return False
    if snapshot.mode == "live" and (
        record.synthetic or record.facts.get("availability") != "registry"
    ):
        return False
    if record.kind != "macro":
        return True
    try:
        event_date = date.fromisoformat(record.facts.get("period", ""))
    except ValueError:
        return False
    return 0 <= (evidence_as_of.date() - event_date).days <= settings.forecast_policy.policy_max_age_days


def _analyze(
    settings: Settings, snapshot: Snapshot, evidence: dict[str, Evidence],
    previous: Analysis | None = None, *, evidence_as_of: datetime | None = None,
) -> Analysis:
    cutoff = evidence_as_of or snapshot.as_of
    return analyze(
        snapshot,
        [record for record in evidence.values() if _scenario_applies(record, snapshot, settings, cutoff)],
        previous,
        model=settings.model, api_key=settings.model_key, base_url=settings.base_url,
        policy=settings.forecast_policy, evidence_as_of=cutoff,
    )


@dataclass
class Desk:
    settings: Settings
    snapshots: dict[str, Snapshot]
    analyses: dict[str, Analysis]
    portfolio: dict
    history: list[dict] = field(default_factory=list)
    accepted: dict[str, dict[str, Evidence]] = field(default_factory=dict)
    seen: set[tuple[str, str]] = field(default_factory=set)
    forecast_versions: dict[str, Analysis] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def refresh(self) -> None:
        """Advance the live session snapshot while preserving the portfolio and forecast lineage."""
        if self.settings.mode != "live":
            raise ValueError("Refresh requires a live desk.")
        with self._lock:
            _reserve_live_run(self.settings)
            fresh_snapshots = _load_snapshots(self.settings)
            snapshots = {
                symbol: _carry_snapshot(snapshot, self.snapshots[symbol])
                for symbol, snapshot in fresh_snapshots.items()
            }
            analyses = {
                symbol: _analyze(self.settings, snapshot, self.accepted.get(symbol, {}), self.analyses[symbol])
                for symbol, snapshot in snapshots.items()
            }
            current_portfolio = portfolio(
                self.settings.companies, snapshots,
                {symbol: analysis.forecast for symbol, analysis in analyses.items()},
                self.settings.limits, previous=self.portfolio,
            )
            self.snapshots, self.analyses, self.portfolio = snapshots, analyses, current_portfolio
            self.forecast_versions.update(
                (analysis.forecast.id, analysis) for analysis in analyses.values()
            )

    def submit(self, company_symbol: str, item: ShockInput) -> dict:
        with self._lock:
            return self._submit(company_symbol, item)

    def _submit(self, company_symbol: str, item: ShockInput) -> dict:
        if company_symbol not in self.snapshots:
            raise ValueError("The company is outside the configured watchlist.")
        if item.symbol and item.symbol.upper() != company_symbol:
            raise ValueError("The submitted symbol must match the comparison company.")
        snapshot = self.snapshots[company_symbol]
        before = self.analyses[company_symbol]
        before_portfolio = self.portfolio
        submitted_at = datetime.now(snapshot.as_of.tzinfo or timezone.utc)
        cutoff = max(snapshot.as_of, submitted_at) if snapshot.mode == "live" else snapshot.as_of
        decision = verify_shock(
            item, snapshot, registry_path=self.settings.registry_path, evidence_as_of=cutoff,
        )
        item_key = (company_symbol, decision.fingerprint)
        duplicate = item_key in self.seen
        after = before
        after_portfolio = before_portfolio
        verified = self.accepted.get(company_symbol, {})
        baseline_ids = {record.id for record in snapshot.evidence}
        additions = {
            record.id: record for record in decision.evidence
            if _scenario_applies(record, snapshot, self.settings, cutoff)
            and record.id not in baseline_ids and record.id not in verified
        }
        if not duplicate and decision.status == "verified" and additions:
            if snapshot.mode == "live":
                _reserve_live_run(self.settings)
            next_evidence = {**verified, **additions}
            after = _analyze(self.settings, snapshot, next_evidence, before, evidence_as_of=cutoff)
            forecasts = {symbol: analysis.forecast for symbol, analysis in self.analyses.items()}
            forecasts[company_symbol] = after.forecast
            after_portfolio = portfolio(
                self.settings.companies, self.snapshots, forecasts, self.settings.limits,
                previous=before_portfolio,
            )
            self.accepted[company_symbol] = next_evidence
            self.analyses[company_symbol] = after
            self.forecast_versions[after.forecast.id] = after
            self.portfolio = after_portfolio
        elif decision.status == "verified" and not duplicate:
            decision = decision.model_copy(update={
                "reason": decision.reason + " No new evidence applies to this company's snapshot."
            })
        self.seen.add(item_key)
        result = {
            "analysis_id": sha256(snapshot.id.encode()).hexdigest()[:16],
            "symbol": company_symbol,
            "submitted_at": submitted_at.isoformat(),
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


def _carry_snapshot(current: Snapshot, previous: Snapshot) -> Snapshot:
    if current.prices or not previous.prices or current.benchmark != previous.benchmark:
        return current
    historical_marks = [
        record.model_copy(update={"freshness": "stale"})
        for record in previous.evidence if record.kind == "price"
    ]
    return current.model_copy(update={
        "id": previous.id,
        "prices": previous.prices,
        "missing_sessions": previous.missing_sessions,
        "evidence": [*current.evidence, *historical_marks],
        "status": current.status + " · prior paired closes shown as stale",
    })


def start(settings: Settings) -> Desk:
    if settings.mode == "live":
        _reserve_live_run(settings)
    snapshots = _load_snapshots(settings)
    # Keep live model fan-out bounded by analyzing one company at a time.
    analyses = {symbol: _analyze(settings, snapshot, {}) for symbol, snapshot in snapshots.items()}
    initial_portfolio = portfolio(
        settings.companies, snapshots,
        {symbol: analysis.forecast for symbol, analysis in analyses.items()},
        settings.limits,
    )
    return Desk(settings, snapshots, analyses, initial_portfolio, forecast_versions={
        analysis.forecast.id: analysis for analysis in analyses.values()
    })
