"""Deterministic paper allocation, mark-to-market and sector stress logic."""
from collections import defaultdict
from decimal import Decimal, ROUND_DOWN, localcontext
from math import fsum, isclose, isfinite

from .contracts import Company, Forecast, RiskLimits, Snapshot

TRADEABLE = {"fresh", "delayed", "replay"}
WEIGHT_TOLERANCE = 1e-12


def _eligible_close(company: Company, snapshot: Snapshot | None) -> tuple | None:
    if snapshot is None or snapshot.company.symbol != company.symbol:
        return None
    available = [row for row in snapshot.prices if row.session <= snapshot.as_of.date()]
    if not available:
        return None
    row = max(available, key=lambda row: row.session)
    if sum(candidate.session == row.session for candidate in available) != 1:
        return None

    quotes = [
        record for record in snapshot.evidence
        if record.kind == "price" and record.scope == company.symbol
        and record.verification == "verified"
        and record.synthetic == (snapshot.mode == "replay")
        and (record.published_at is None or record.published_at <= snapshot.as_of)
    ]
    if len(quotes) != 1:
        return None
    quote = quotes[0]
    if quote.facts.get("period") != row.session.isoformat():
        return None
    try:
        if float(quote.facts["value"]) != row.stock:
            return None
    except (KeyError, ValueError):
        return None

    freshness = quote.freshness
    if snapshot.mode == "replay":
        freshness = "replay" if freshness == "historical" else "unknown"
    basis = quote.facts.get("basis") or quote.facts.get("metric") or "unspecified"
    return row.stock, row.session.isoformat(), freshness, basis


def _marked_position(company: Company, snapshot: Snapshot | None, old: dict) -> dict:
    shares = old.get("shares", 0.0)
    old_session = old.get("latest_session")
    old_mark = old.get("mark")
    old_mode = old.get("mark_mode")
    old_basis = old.get("mark_basis")
    if shares and old_mode and snapshot is not None and old_mode != snapshot.mode:
        raise ValueError("Start a separate paper ledger when switching market data modes.")

    carried = {
        "mark": old_mark,
        "latest_session": old_session,
        "mark_status": "carried" if old_mark is not None else "missing",
        "mark_mode": old_mode,
        "mark_basis": old_basis,
        "mark_snapshot_id": old.get("mark_snapshot_id"),
        "shares": shares,
        "market_value": old.get("market_value", 0.0),
    }
    candidate = _eligible_close(company, snapshot)
    if candidate is None:
        return carried
    mark, session, status, basis = candidate
    if old_session and (session < old_session or (shares and old_basis and basis != old_basis)):
        return carried

    if shares and session == old_session and mark == old_mark:
        value = carried["market_value"]
    elif shares and old_session < session and basis.casefold().startswith("adjusted "):
        previous_closes = [row.stock for row in snapshot.prices if row.session.isoformat() == old_session]
        if len(previous_closes) != 1:
            return carried
        # Compare both closes on the new provider vintage. A split/dividend may
        # revise historical prices without changing the ledger's opening NAV.
        value = carried["market_value"] * (mark / previous_closes[0])
        shares = value / mark
    else:
        value = shares * mark

    if not isfinite(value) or not isfinite(shares):
        return carried
    return {
        "mark": mark,
        "latest_session": session,
        "mark_status": status,
        "mark_mode": snapshot.mode,
        "mark_basis": basis,
        "mark_snapshot_id": snapshot.id,
        "shares": shares,
        "market_value": value,
    }


def _propose(forecast: Forecast | None, limits: RiskLimits) -> float:
    if forecast is None or forecast.probability is None:
        return 0.0
    edge = Decimal(str(forecast.probability)) - Decimal(str(limits.sizing_probability_floor))
    return max(0.0, float(Decimal(str(limits.sizing_scale)) * edge))


def _target_value(weight: float, nav: float) -> float:
    with localcontext() as context:
        context.prec = 35
        cents = Decimal(str(weight)) * Decimal(str(nav)) * 100
        return float(cents.to_integral_value(rounding=ROUND_DOWN) / 100)


def _breached(drawdown: float, threshold: float) -> bool:
    return drawdown >= threshold or isclose(drawdown, threshold, rel_tol=WEIGHT_TOLERANCE)


def portfolio(
    companies: list[Company],
    snapshots: dict[str, Snapshot],
    forecasts: dict[str, Forecast],
    limits: RiskLimits,
    *,
    previous: dict | None = None,
) -> dict:
    """Mark prior shares to the supplied closes before applying a paper rebalance.

    Missing marks carry forward. Stale and carried marks value existing holdings
    and freeze orders. An abstention targets cash when the mark is executable.
    On a drawdown trigger, executable targets can only decrease and the rebalance
    aims for the cash floor. Weight targets round down to cents before conversion
    to fractional paper units.
    """
    if len({company.symbol for company in companies}) != len(companies):
        raise ValueError("Each company must appear once in the portfolio.")
    if len({snapshot.mode for snapshot in snapshots.values()}) > 1:
        raise ValueError("A paper ledger requires a single market data mode.")

    old_state = previous or {}
    old_positions = {row["symbol"]: row for row in old_state.get("positions", [])}
    watchlist = {company.symbol: company for company in companies}
    universe = dict(watchlist)
    for symbol, row in old_positions.items():
        if symbol not in universe and row["shares"] > 0:
            universe[symbol] = Company(symbol=symbol, name=row["name"], sector=row["sector"])

    positions = []
    for symbol, company in universe.items():
        old = old_positions.get(symbol, {})
        snapshot = snapshots.get(symbol)
        marked = _marked_position(company, snapshot, old)
        forecast = forecasts.get(symbol)
        if (
            forecast is not None
            and (forecast.symbol != symbol or snapshot is None or forecast.snapshot_id != snapshot.id)
        ):
            forecast = None
        positions.append({
            "symbol": symbol,
            "name": company.name,
            "sector": company.sector,
            **marked,
            "proposed_weight": _propose(forecast, limits) if symbol in watchlist else 0.0,
            "accepted_weight": 0.0,
            "rules": [],
        })

    try:
        nav = fsum([old_state.get("cash", limits.starting_cash), *(row["market_value"] for row in positions)])
    except OverflowError as error:
        raise ValueError("Current marks exceed the paper ledger's maximum valuation.") from error
    high_water = max(old_state.get("high_water_mark", limits.starting_cash), nav)
    drawdown = max(0.0, 1 - nav / high_water)
    triggered = _breached(drawdown, limits.drawdown_trigger)

    locked_weights = defaultdict(float)
    liquid_weights = defaultdict(float)
    for row in positions:
        current_weight = row["market_value"] / nav if nav else 0.0
        if row["mark_status"] not in TRADEABLE:
            locked_weights[row["sector"]] += current_weight
            row["accepted_weight"] = current_weight
            row["rules"].append("No orders at a missing or stale mark.")
            continue
        target = min(row["proposed_weight"], limits.position_cap)
        if target < row["proposed_weight"]:
            row["rules"].append("Position cap reduced the proposal.")
        if triggered:
            target = min(target, current_weight)
            row["rules"].append("Drawdown trigger blocks increases in holdings.")
        liquid_weights[row["sector"]] += target
        row["accepted_weight"] = target

    liquid_positions = [row for row in positions if row["mark_status"] in TRADEABLE]
    for row in liquid_positions:
        total = liquid_weights[row["sector"]]
        available = max(0.0, limits.sector_cap - locked_weights[row["sector"]])
        if total > available and row["accepted_weight"] > 0:
            row["accepted_weight"] *= available / total
            row["rules"].append("Sector cap reduced the proposal.")

    cash_floor = limits.cash_floor if triggered else 0.0
    available = max(0.0, 1 - cash_floor - sum(locked_weights.values()))
    total_liquid_weight = sum(row["accepted_weight"] for row in liquid_positions)
    for row in liquid_positions:
        if total_liquid_weight > available and row["accepted_weight"] > 0:
            row["accepted_weight"] *= available / total_liquid_weight
            if triggered:
                row["rules"].append("Drawdown cash floor reduced the proposal.")
            else:
                row["rules"].append("Available cash reduced the proposal.")
        target_value = _target_value(row["accepted_weight"], nav)
        shares = target_value / row["mark"]
        if not isfinite(shares):
            row["rules"].append("Mark is outside the paper ledger's executable precision.")
            target_value = row["market_value"]
        else:
            row["shares"] = shares
            row["market_value"] = target_value
        row["accepted_weight"] = target_value / nav if nav else 0.0

    cash = max(0.0, nav - fsum(row["market_value"] for row in positions))
    cash_weight = cash / nav if nav else 0.0
    sector_weights = defaultdict(float)
    for row in positions:
        sector_weights[row["sector"]] += row["accepted_weight"]

    notes = []
    if triggered:
        notes.append("Drawdown trigger active. The rebalance blocks additional equity exposure.")
    if cash_weight + WEIGHT_TOLERANCE < cash_floor:
        notes.append("Frozen positions prevented the drawdown cash floor from being reached.")
    if (
        any(weight > limits.sector_cap + WEIGHT_TOLERANCE for weight in sector_weights.values())
        or any(row["accepted_weight"] > limits.position_cap + WEIGHT_TOLERANCE for row in positions)
    ):
        notes.append("Frozen holdings exceed an exposure cap and await an executable mark.")
    if any(row["mark_status"] not in TRADEABLE for row in positions):
        notes.append("Missing or stale marks block simulated orders in affected positions.")

    return {
        "nav": nav,
        "high_water_mark": high_water,
        "drawdown": drawdown,
        "drawdown_triggered": triggered,
        "cash": cash,
        "cash_weight": cash_weight,
        "positions": positions,
        "sector_weights": dict(sector_weights),
        "status": " ".join(notes) or "Paper allocations applied.",
    }


def stress(portfolio_result: dict, sector_shocks: dict[str, float], limits: RiskLimits) -> dict:
    """Reprice existing holdings under hypothetical sector returns without trading."""
    for shock in sector_shocks.values():
        if not isfinite(shock) or shock < -1:
            raise ValueError("A sector shock must be finite and at least −100%.")

    nav = portfolio_result["nav"]
    contributions = []
    for row in portfolio_result["positions"]:
        shock = sector_shocks.get(row["sector"], 0.0)
        pnl = row["market_value"] * shock
        if not isfinite(pnl):
            raise ValueError("Sector shock exceeds the paper ledger's maximum valuation.")
        contributions.append({
            "symbol": row["symbol"],
            "sector": row["sector"],
            "shock": shock,
            "contribution": pnl / nav if nav else 0.0,
            "pnl": pnl,
        })

    try:
        pnl = fsum(row["pnl"] for row in contributions)
    except OverflowError as error:
        raise ValueError("Sector shocks exceed the paper ledger's maximum valuation.") from error
    stressed_nav = max(0.0, nav + pnl)
    if not isfinite(stressed_nav):
        raise ValueError("Sector shocks exceed the paper ledger's maximum valuation.")
    drawdown = max(0.0, 1 - stressed_nav / portfolio_result["high_water_mark"])
    return {
        "starting_nav": nav,
        "stressed_nav": stressed_nav,
        "scenario_return": pnl / nav if nav else 0.0,
        "drawdown": drawdown,
        "drawdown_triggered": _breached(drawdown, limits.drawdown_trigger),
        "contributions": contributions,
    }
