"""Deterministic paper allocation, mark-to-market and sector stress logic."""
from collections import defaultdict
from decimal import Decimal
from math import floor, isfinite

from .contracts import Company, Forecast, RiskLimits, Snapshot

TRADEABLE = {"fresh", "delayed", "replay"}
WEIGHT_TOLERANCE = 1e-12


def _mark(company: Company, snapshot: Snapshot | None, old: dict) -> tuple:
    if snapshot is not None and snapshot.company.symbol == company.symbol:
        row = max(
            (row for row in snapshot.prices if row.session <= snapshot.as_of.date()),
            key=lambda row: row.session,
            default=None,
        )
        if row is not None and isfinite(row.stock):
            session = row.session.isoformat()
            if old.get("latest_session") is None or session >= old["latest_session"]:
                quote = next(
                    (
                        record for record in snapshot.evidence
                        if record.kind == "price" and record.scope == company.symbol
                        and record.verification == "verified"
                        and record.synthetic == (snapshot.mode == "replay")
                    ),
                    None,
                )
                freshness = quote.freshness if quote is not None else "unknown"
                status = "replay" if snapshot.mode == "replay" and freshness == "historical" else freshness
                return row.stock, session, status
    status = "carried" if old.get("mark") is not None else "missing"
    return old.get("mark"), old.get("latest_session"), status


def _propose(forecast: Forecast | None) -> float:
    if forecast is None or forecast.probability is None:
        return 0.0
    # Use the recorded decimal probability so exact cent targets do not lose
    # a cent to cancellation in probability minus 0.50.
    probability = Decimal(str(forecast.probability))
    return max(0.0, float(2 * probability - 1))


def portfolio(
    companies: list[Company],
    snapshots: dict[str, Snapshot],
    forecasts: dict[str, Forecast],
    limits: RiskLimits,
    *,
    previous: dict | None = None,
) -> dict:
    """Mark prior shares to the supplied closes before applying a paper rebalance.

    Missing marks carry forward. Stale and carried marks value existing shares but
    freeze orders. On a drawdown trigger, liquid targets can only decrease and
    the rebalance aims for the cash floor. Weight targets are rounded down to
    cents before converting to fractional shares.
    """
    if not isfinite(limits.starting_cash):
        raise ValueError("Starting cash must be finite.")
    if len({company.symbol for company in companies}) != len(companies):
        raise ValueError("Each company must appear once in the portfolio.")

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
        mark, session, status = _mark(company, snapshot, old)
        shares = old.get("shares", 0.0)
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
            "mark": mark,
            "latest_session": session,
            "mark_status": status,
            "shares": shares,
            "market_value": shares * mark if mark is not None else 0.0,
            "proposed_weight": _propose(forecast) if symbol in watchlist else 0.0,
            "accepted_weight": 0.0,
            "rules": [],
        })

    nav = old_state.get("cash", limits.starting_cash) + sum(row["market_value"] for row in positions)
    high_water = max(old_state.get("high_water_mark", limits.starting_cash), nav)
    drawdown = max(0.0, 1 - nav / high_water)
    triggered = drawdown + WEIGHT_TOLERANCE >= limits.drawdown_trigger

    locked_weights = defaultdict(float)
    liquid_weights = defaultdict(float)
    for row in positions:
        current_weight = row["market_value"] / nav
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
        target_value = floor(row["accepted_weight"] * nav * 100) / 100
        row["shares"] = target_value / row["mark"]
        row["market_value"] = target_value
        row["accepted_weight"] = target_value / nav

    cash = max(0.0, nav - sum(row["market_value"] for row in positions))
    cash_weight = cash / nav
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
        contributions.append({
            "symbol": row["symbol"],
            "sector": row["sector"],
            "shock": shock,
            "contribution": pnl / nav,
            "pnl": pnl,
        })

    pnl = sum(row["pnl"] for row in contributions)
    stressed_nav = max(0.0, nav + pnl)
    drawdown = max(0.0, 1 - stressed_nav / portfolio_result["high_water_mark"])
    return {
        "starting_nav": nav,
        "stressed_nav": stressed_nav,
        "scenario_return": pnl / nav,
        "drawdown": drawdown,
        "drawdown_triggered": drawdown + WEIGHT_TOLERANCE >= limits.drawdown_trigger,
        "contributions": contributions,
    }
