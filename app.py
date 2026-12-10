"""Streamlit interface for the PromptWaves research desk."""

import json
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st
from pydantic import BaseModel, ValidationError

from promptwaves.contracts import Analysis, Evidence, ShockInput
from promptwaves.engine import Desk, get_settings, start
from promptwaves.portfolio import stress
from promptwaves.sources import load_presets


def probability(value: float | None) -> str:
    return "Abstained" if value is None else f"{value:.2%}"


def money(value: float) -> str:
    return f"₹{value:,.2f}"


def render_sources(records: list[Evidence], group: str) -> None:
    if not records:
        st.caption("No supporting records are available.")
    for record in records:
        title = f"{record.id} · {record.publisher} · {record.locator}"
        with st.expander(title):
            published = (
                record.published_at.isoformat(timespec="minutes")
                if record.published_at else "date unavailable"
            )
            provenance = "Synthetic replay data" if record.synthetic else "Attributed source"
            st.caption(f"{provenance} · {record.verification} · {record.freshness} · {published}")
            st.text(record.excerpt)
            st.caption(
                f"{record.kind.title()} · {record.scope} · "
                f"Retrieved {record.retrieved_at.isoformat(timespec='minutes')}"
            )
            if record.facts:
                st.table(pd.DataFrame(record.facts.items(), columns=["Field", "Value"]))
            if record.url and urlsplit(record.url).scheme == "https":
                st.link_button("Open original source", record.url, key=f"{group}-{record.id}")


def research(snapshot, analysis: Analysis) -> None:
    forecast = analysis.forecast
    st.subheader(snapshot.company.name)
    st.caption(f"{snapshot.company.symbol} · {snapshot.company.sector} · {snapshot.status}")
    three = st.columns(3)
    three[0].metric("Outperformance estimate", probability(forecast.probability))
    three[1].metric("Forecast horizon", f"{forecast.horizon} sessions")
    three[2].metric("Benchmark", snapshot.benchmark)
    st.write(forecast.event)
    st.caption(f"{forecast.return_basis} · {analysis.model_status}")
    st.write(analysis.thesis)
    st.info(analysis.risk, icon=":material/info:")
    if snapshot.prices:
        closes = pd.DataFrame([row.model_dump() for row in snapshot.prices]).set_index("session")
        indexed = closes.div(closes.iloc[0]).mul(100)
        indexed.columns = [snapshot.company.symbol, snapshot.benchmark]
        st.subheader("Closing prices, indexed to 100")
        st.line_chart(indexed, color=["#73E1B5", "#8DAEFF"])
        with st.expander("Paired closing prices"):
            st.dataframe(closes, width="stretch")
    else:
        st.info("Paired closing prices are unavailable for this snapshot.")
    with st.expander("Forecast method and historical evaluation"):
        st.caption(
            f"Forecast {forecast.id} · Snapshot {forecast.snapshot_id} · "
            f"Issued {forecast.issued_at.isoformat(timespec='minutes')}"
        )
        st.write(forecast.rationale)
        st.caption(
            f"Start session {forecast.start_session or ('first close after issue' if forecast.start_after_issue else 'unavailable')} · "
            f"End at {forecast.end_convention} · {forecast.method}"
        )
        scores = analysis.evaluation
        if scores:
            st.write(scores.get("label", "Historical evaluation"))
            st.caption(
                f"Resolved {scores.get('resolved', 0)} · "
                f"Unresolved {scores.get('unresolved', 0)} · "
                f"Abstained {scores.get('abstained', 0)}"
            )
            if scores.get("brier") is None:
                st.write("There are no resolved forecasts to score.")
            else:
                st.write(
                    f"Brier loss {scores['brier']:.4f} · 50% reference "
                    f"{scores['reference_brier']:.4f} · Lower is better"
                )
                st.caption(f"{scores['first_start']} to {scores['last_end']}")
            st.write(scores.get("method", ""))
            st.caption(scores.get("limits", ""))


def debate(snapshot, analysis: Analysis, accepted: dict) -> None:
    st.subheader("Analyst debate")
    st.caption(analysis.model_status)
    for brief in analysis.briefs:
        with st.expander(brief.role.title()):
            st.text(brief.claim)
            if brief.evidence_ids:
                st.caption("Evidence IDs · " + " · ".join(brief.evidence_ids))
            st.write("**Uncertainty** " + brief.uncertainty)
            st.write("**What would change this view** " + brief.change_condition)
            st.write("**Rebuttal** " + brief.rebuttal)
    st.subheader("Judge’s view")
    st.write(analysis.thesis)
    st.write(analysis.forecast.rationale)
    if analysis.forecast.evidence_ids:
        st.caption("Evidence IDs · " + " · ".join(analysis.forecast.evidence_ids))
    st.subheader("Source passages")
    render_sources([*snapshot.evidence, *accepted.values()], "desk")


def paper_portfolio(desk: Desk) -> None:
    result = desk.portfolio
    limits = desk.settings.limits
    st.subheader("Paper holdings")
    st.caption(
        f"Position cap {limits.position_cap:.0%} · Sector cap {limits.sector_cap:.0%} · "
        f"Drawdown trigger {limits.drawdown_trigger:.0%} · Breach cash floor {limits.cash_floor:.0%}"
    )
    cols = st.columns(3)
    cols[0].metric("Paper NAV", money(result["nav"]))
    cols[1].metric("Cash", f"{result['cash_weight']:.1%}")
    cols[2].metric("Observed drawdown", f"{result['drawdown']:.1%}")
    st.caption(f"Cash {money(result['cash'])} · High-water mark {money(result['high_water_mark'])}")
    st.write(result["status"])
    holdings = [
        {
            "Symbol": row["symbol"],
            "Sector": row["sector"],
            "Mark": money(row["mark"]) if row["mark"] is not None else "Unavailable",
            "As of": row["latest_session"],
            "Price status": row["mark_status"],
            "Proposed": f"{row['proposed_weight']:.1%}",
            "Accepted": f"{row['accepted_weight']:.1%}",
            "Paper units": f"{row['shares']:.4f}",
            "Value": money(row["market_value"]),
            "Rules": " · ".join(row["rules"]),
        }
        for row in result["positions"]
    ]
    st.dataframe(pd.DataFrame(holdings), hide_index=True, width="stretch")
    if result["sector_weights"]:
        st.caption(
            "Sector exposure · " + " · ".join(
                f"{sector} {weight:.1%}" for sector, weight in result["sector_weights"].items()
            )
        )

    st.subheader("Sector stress test")
    st.caption("Simulate simultaneous price changes to current holdings. Cash is held constant.")
    sectors = sorted({company.sector for company in desk.settings.companies})
    controls = st.columns(len(sectors))
    shocks = {
        sector: column.slider(f"{sector} price change (%)", -100, 100, -10, key=f"stress-{sector}") / 100
        for sector, column in zip(sectors, controls)
    }
    scenario = stress(result, shocks, limits)
    cols = st.columns(3)
    cols[0].metric("Starting NAV", money(scenario["starting_nav"]))
    cols[1].metric("Stressed NAV", money(scenario["stressed_nav"]))
    cols[2].metric("Scenario return", f"{scenario['scenario_return']:+.1%}")
    active = "triggered" if scenario["drawdown_triggered"] else "below trigger"
    st.caption(f"Hypothetical drawdown {scenario['drawdown']:.1%} · {active}")
    contributions = [
        {
            "Symbol": row["symbol"],
            "Sector": row["sector"],
            "Scenario shock": f"{row['shock']:+.0%}",
            "NAV contribution": f"{row['contribution']:+.2%}",
            "Paper gain/loss": money(row["pnl"]),
        }
        for row in scenario["contributions"]
    ]
    if contributions:
        st.dataframe(pd.DataFrame(contributions), hide_index=True, width="stretch")


def prefill(preset: ShockInput) -> None:
    st.session_state.shock_text = preset.text
    st.session_state.shock_url = preset.url
    st.session_state.shock_symbol = preset.symbol


def export_value(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    return obj.isoformat()


def shock_result(result: dict) -> None:
    decision = result["decision"]
    before = result["before"]
    after = result["after"]
    st.subheader(f"{decision.status.title()} · {result['symbol']}")
    st.write(decision.reason)
    if result["duplicate"]:
        st.info("This submission matches an item already reviewed for this company.")
    left, right = st.columns(2, border=True)
    left.markdown("**Before**")
    left.write(before.thesis)
    left.caption(f"Forecast {before.forecast.id}")
    right.markdown("**After**")
    right.write(after.thesis)
    right.caption(f"Forecast {after.forecast.id}")
    previous_p, current_p = before.forecast.probability, after.forecast.probability
    delta = None if previous_p is None or current_p is None else f"{(current_p - previous_p) * 100:+.1f} pp"
    left.metric("Before probability", probability(previous_p))
    right.metric("After probability", probability(current_p), delta)
    portfolio_before, portfolio_after = result["before_portfolio"], result["after_portfolio"]
    left.metric("Before paper NAV", money(portfolio_before["nav"]))
    right.metric("After paper NAV", money(portfolio_after["nav"]))
    left.metric("Before cash weight", f"{portfolio_before['cash_weight']:.1%}")
    right.metric("After cash weight", f"{portfolio_after['cash_weight']:.1%}")
    before_weights = {
        row["symbol"]: row["accepted_weight"] for row in portfolio_before["positions"]
    }
    changes = [
        {"Symbol": row["symbol"], "Before": f"{before_weights.get(row['symbol'], 0):.2%}",
         "After": f"{row['accepted_weight']:.2%}"}
        for row in portfolio_after["positions"]
    ]
    if changes:
        st.dataframe(pd.DataFrame(changes), hide_index=True, width="stretch")
    st.caption(
        f"Analysis {result['analysis_id']} · Frozen price snapshot {after.forecast.snapshot_id}"
    )
    if decision.evidence:
        st.markdown("**Verification evidence**")
        render_sources(decision.evidence, "shock")
    else:
        st.caption("No source passages qualified as evidence for this submission.")


def market_shock(desk: Desk, symbol: str) -> None:
    st.subheader("Submit a market item")
    st.caption(f"Compare before and after for {symbol}. Presets fill fields you can edit.")
    presets = load_presets(desk.settings.replay_path)
    if presets:
        cols = st.columns(len(presets))
        for col, (label, preset) in zip(cols, presets.items()):
            col.button(label, on_click=prefill, args=(preset,), width="stretch")
    with st.form("market-shock"):
        text = st.text_area("Headline or source text", key="shock_text", max_chars=2000)
        url = st.text_input("Source URL (optional)", key="shock_url", max_chars=500)
        submitted_symbol = st.text_input("Symbol (optional)", key="shock_symbol", max_chars=24)
        submitted = st.form_submit_button("Verify and compare", type="primary")
    if submitted:
        try:
            item = ShockInput(text=text.strip(), url=url.strip(), symbol=submitted_symbol.strip().upper())
        except ValidationError:
            st.warning("Enter a headline or source text to continue.")
        else:
            if item.symbol and item.symbol != symbol:
                st.warning(f"Enter {symbol} or leave the optional symbol blank.")
                return
            try:
                with st.spinner("Checking source evidence and preparing the comparison…"):
                    st.session_state.last_shock = desk.submit(symbol, item)
            except (OSError, ValueError, RuntimeError):
                st.error("This item could not be assessed. Your earlier analysis is available.")
    result = st.session_state.get("last_shock")
    if result and result["symbol"] == symbol:
        shock_result(result)
    with st.expander("Session review history"):
        items = [record for record in desk.history if record["symbol"] == symbol]
        if not items:
            st.caption("No items reviewed for this company yet.")
        for record in reversed(items):
            st.caption(record["decision"].status.title())
            st.text(record["item"].text)
        st.caption("The review history resets when this session is closed.")
        st.download_button(
            "Download session JSON",
            json.dumps({
                "mode": desk.settings.mode,
                "snapshots": desk.snapshots,
                "analyses": desk.analyses,
                "forecast_versions": desk.forecast_versions,
                "portfolio": desk.portfolio,
                "history": desk.history,
            }, default=export_value, indent=2),
            file_name="promptwaves-session.json",
            mime="application/json",
            disabled=not desk.history,
        )


def main() -> None:
    st.set_page_config(page_title="PromptWaves Research Desk", page_icon="📈", layout="wide")
    st.title("PromptWaves Research Desk")
    st.caption("Equity research and paper simulation for educational use.")
    if "desk" not in st.session_state:
        try:
            settings = get_settings()
            with st.spinner("Loading the watchlist, validating sources and preparing analyst views…"):
                st.session_state.desk = start(settings)
        except (ValueError, RuntimeError, OSError):
            st.error("The research desk could not start. Check the server configuration and try again.")
            return
    desk: Desk = st.session_state.desk
    if desk.settings.mode == "replay":
        st.warning(f"Replay mode · {desk.settings.mode_reason}", icon=":material/history:")
    else:
        st.caption(f"Latest-available mode · {desk.settings.mode_reason}")

    names = {company.symbol: company.name for company in desk.settings.companies}
    symbol = st.selectbox("Company", options=list(names), format_func=names.get)
    snapshot = desk.snapshots[symbol]
    research_tab, debate_tab, portfolio_tab, shock_tab = st.tabs(
        ["Research", "Evidence & Debate", "Paper Portfolio", "Market Shock"]
    )
    # Render submission first so the other tabs see a newly committed analysis in this run.
    with shock_tab:
        market_shock(desk, symbol)
    analysis = desk.analyses[symbol]
    with research_tab:
        research(snapshot, analysis)
    with debate_tab:
        debate(snapshot, analysis, desk.accepted.get(symbol, {}))
    with portfolio_tab:
        paper_portfolio(desk)


if __name__ == "__main__":
    main()
