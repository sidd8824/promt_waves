from datetime import date, datetime, timezone

import pytest

from promptwaves.contracts import Company, Evidence, Forecast, PriceRow, RiskLimits, Snapshot
from promptwaves.portfolio import portfolio, stress

DAY_ONE = date(2025, 2, 6)
DAY_TWO = date(2025, 2, 7)
DAY_FOUR = date(2025, 2, 10)
TECH_A = Company(symbol="A", name="Technology A", sector="Technology")
TECH_B = Company(symbol="B", name="Technology B", sector="Technology")
BANK = Company(symbol="C", name="Bank C", sector="Finance")


def snapshot(company, *, close=100, session=DAY_ONE, freshness="delayed", as_of=None):
    stamp = datetime.combine(as_of or session, datetime.min.time(), timezone.utc)
    evidence = Evidence(
        id=f"{company.symbol}-price",
        publisher="Test market feed",
        kind="price",
        scope=company.symbol,
        retrieved_at=stamp,
        locator=str(session),
        excerpt="Test close",
        freshness=freshness,
        synthetic=freshness == "historical",
        facts={"period": str(session), "value": str(close)},
    )
    return Snapshot(
        id=f"{company.symbol}-{session}",
        mode="replay" if evidence.synthetic else "live",
        company=company,
        benchmark="Index",
        as_of=stamp,
        prices=[PriceRow(session=session, stock=close, benchmark=100)],
        evidence=[evidence],
        status=freshness,
    )


def forecasts_for(snapshots, probability=1):
    return {
        symbol: Forecast(
            id=f"{symbol}-forecast",
            symbol=symbol,
            benchmark="Index",
            issued_at=source.as_of,
            snapshot_id=source.id,
            method="test",
            probability=probability,
            rationale="For rule testing",
        )
        for symbol, source in snapshots.items()
    }


def test_proposals_scale_to_position_sector_and_available_cash():
    companies = [TECH_A, TECH_B, BANK]
    snapshots = {company.symbol: snapshot(company, freshness="historical") for company in companies}
    result = portfolio(companies, snapshots, forecasts_for(snapshots), RiskLimits())
    rows = result["positions"]

    assert [row["proposed_weight"] for row in rows] == [1, 1, 1]
    assert [row["accepted_weight"] for row in rows] == pytest.approx([.20, .20, .25])
    assert result["sector_weights"] == pytest.approx({"Technology": .40, "Finance": .25})
    assert result["cash_weight"] == pytest.approx(.35)
    assert sum(row["accepted_weight"] for row in rows) + result["cash_weight"] == pytest.approx(1)
    assert result["cash"] + sum(row["market_value"] for row in rows) == result["nav"]
    assert len(rows[0]["rules"]) == 2

    limits = RiskLimits(position_cap=1, sector_cap=1)
    scaled = portfolio(companies, snapshots, forecasts_for(snapshots), limits)
    assert [row["accepted_weight"] for row in scaled["positions"]] == [.25, .25, .50]
    assert scaled["cash"] == 0


def test_missing_quote_carries_previous_mark_and_stale_quote_blocks_orders():
    companies = [TECH_A, TECH_B]
    snapshots = {"A": snapshot(TECH_A), "B": snapshot(TECH_B)}
    first = portfolio(companies, snapshots, forecasts_for(snapshots), RiskLimits())
    stale = {"A": snapshot(TECH_A, close=110, session=DAY_TWO, freshness="stale", as_of=DAY_FOUR)}
    second = portfolio(companies, stale, {}, RiskLimits(), previous=first)

    assert second["nav"] == 102000
    assert second["high_water_mark"] == 102000
    assert [row["shares"] for row in second["positions"]] == [200, 200]
    assert [row["mark_status"] for row in second["positions"]] == ["stale", "carried"]
    assert [row["latest_session"] for row in second["positions"]] == [str(DAY_TWO), str(DAY_ONE)]


def test_gap_can_cross_drawdown_trigger_and_activates_cash_floor():
    companies = [TECH_A, TECH_B, BANK]
    snapshots = {company.symbol: snapshot(company) for company in companies}
    limits = RiskLimits(cash_floor=.75)
    first = portfolio(companies, snapshots, forecasts_for(snapshots), limits)
    # 40% of starting NAV was in technology. A 25% gap hits the 10% trigger.
    latest = {
        company.symbol: snapshot(
            company, close=75 if company.sector == "Technology" else 100, session=DAY_FOUR,
        )
        for company in companies
    }
    second = portfolio(companies, latest, forecasts_for(latest), limits, previous=first)
    assert second["nav"] == 90000
    assert second["high_water_mark"] == 100000
    assert second["drawdown"] == pytest.approx(.10)
    assert second["drawdown_triggered"]
    assert second["cash_weight"] >= .75
    assert all(new["shares"] <= old["shares"] for new, old in zip(second["positions"], first["positions"]))
    assert any("cash floor" in rule for row in second["positions"] for rule in row["rules"])


def test_stress_uses_existing_holdings_without_modifying_observed_drawdown():
    companies = [TECH_A, TECH_B, BANK]
    snapshots = {company.symbol: snapshot(company) for company in companies}
    limits = RiskLimits()
    first = portfolio(companies, snapshots, forecasts_for(snapshots), limits)
    scenario = stress(first, {"Technology": -.25, "Finance": .04}, limits)
    assert scenario["starting_nav"] == 100000
    assert [row["pnl"] for row in scenario["contributions"]] == [-5000, -5000, 1000]
    assert scenario["scenario_return"] == pytest.approx(-.09)
    assert scenario["stressed_nav"] == 91000
    assert not scenario["drawdown_triggered"]
    assert stress(first, {"Technology": -.25}, limits)["drawdown_triggered"]
    assert first["drawdown"] == 0
    with pytest.raises(ValueError):
        stress(first, {"Technology": -1.01}, limits)


def test_stale_above_cap_cannot_be_sold_and_blocks_sector_expansion():
    limits = RiskLimits(position_cap=.4, sector_cap=.4)
    companies = [TECH_A, TECH_B]
    prior = {"A": snapshot(TECH_A)}
    first = portfolio(companies, prior, forecasts_for(prior), limits)
    latest = {
        "A": snapshot(TECH_A, close=200, session=DAY_TWO, freshness="stale"),
        "B": snapshot(TECH_B, session=DAY_TWO),
    }
    result = portfolio(companies, latest, forecasts_for(latest), limits, previous=first)
    assert [row["shares"] for row in result["positions"]] == [400, 0]
    assert "exceed an exposure cap" in result["status"]


def test_unresolved_forecast_and_missing_quote_keep_cash():
    prices = {"A": snapshot(TECH_A)}
    result = portfolio([TECH_A, BANK], prices, forecasts_for(prices, None), RiskLimits())
    assert result["cash_weight"] == 1
    assert result["positions"][1]["mark_status"] == "missing"


def test_verified_close_metadata_must_match_latest_row():
    source = snapshot(TECH_A)
    before = portfolio([TECH_A], {"A": source}, forecasts_for({"A": source}), RiskLimits())
    wrong_claim = snapshot(TECH_A, close=190, session=DAY_TWO)
    wrong_claim.evidence[0].facts["value"] = "170"
    result = portfolio([TECH_A], {"A": wrong_claim}, {}, RiskLimits(), previous=before)
    assert result["nav"] == before["nav"]
    assert result["positions"][0]["mark_status"] == "carried"
    assert result["positions"][0]["mark_snapshot_id"] == source.id


def test_market_mode_cannot_change_under_existing_holdings():
    source = snapshot(TECH_A)
    before = portfolio([TECH_A], {"A": source}, forecasts_for({"A": source}), RiskLimits())
    with pytest.raises(ValueError, match="separate paper ledger"):
        portfolio(
            [TECH_A], {"A": snapshot(TECH_A, freshness="historical")}, {},
            RiskLimits(), previous=before,
        )


def test_adjusted_provider_vintage_rebases_units_without_false_drawdown():
    before_snapshot = snapshot(TECH_A)
    before_snapshot.evidence[0].facts["basis"] = "adjusted daily close"
    before_prices = {"A": before_snapshot}
    before = portfolio([TECH_A], before_prices, forecasts_for(before_prices), RiskLimits())

    later = snapshot(TECH_A, close=55, session=DAY_TWO, freshness="stale")
    later.evidence[0].facts["basis"] = "adjusted daily close"
    later.prices.insert(0, PriceRow(session=DAY_ONE, stock=50, benchmark=100))
    result = portfolio([TECH_A], {"A": later}, {}, RiskLimits(), previous=before)

    assert result["positions"][0]["shares"] == pytest.approx(500)
    assert result["positions"][0]["market_value"] == pytest.approx(27500)
    assert result["nav"] == pytest.approx(102500)
    assert result["high_water_mark"] == pytest.approx(102500)
    assert not result["drawdown_triggered"]

    later.prices.pop(0)
    frozen = portfolio([TECH_A], {"A": later}, {}, RiskLimits(), previous=before)
    assert frozen["nav"] == before["nav"]
    assert frozen["positions"][0]["mark_status"] == "carried"


def test_custom_sizing_policy_and_cent_rounding():
    prices = {"A": snapshot(TECH_A)}
    limits = RiskLimits(sizing_probability_floor=.55, sizing_scale=1.25)
    result = portfolio([TECH_A], prices, forecasts_for(prices, .60), limits)
    assert result["positions"][0]["proposed_weight"] == .0625
    assert result["positions"][0]["market_value"] == 6250


def test_valuation_and_stress_reject_unrepresentable_market_values():
    prices = {"A": snapshot(TECH_A)}
    result = portfolio([TECH_A], prices, forecasts_for(prices), RiskLimits())
    with pytest.raises(ValueError, match="maximum valuation"):
        stress(result, {"Technology": 1e308}, RiskLimits())


def test_mixed_input_modes_cannot_open_new_holdings():
    prices = {"A": snapshot(TECH_A), "B": snapshot(TECH_B, freshness="historical")}
    with pytest.raises(ValueError, match="single market data mode"):
        portfolio([TECH_A, TECH_B], prices, forecasts_for(prices), RiskLimits())
