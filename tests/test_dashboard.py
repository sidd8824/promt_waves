from pathlib import Path

from streamlit.testing.v1 import AppTest

from promptwaves.sources import PRESETS


def test_preset_prefills_and_custom_missing_evidence_uses_form(monkeypatch):
    monkeypatch.setenv("PW_MODE", "replay")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.run(timeout=20)
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Research", "Evidence & Debate", "Paper Portfolio", "Market Shock",
    ]
    preset = next(iter(PRESETS))
    next(button for button in app.button if button.label == preset).click().run(timeout=20)
    assert app.text_area(key="shock_text").value == PRESETS[preset].text
    assert not app.session_state.desk.history

    claim = "TCS allegedly closed every regional payroll office overnight."
    app.text_area(key="shock_text").set_value(claim)
    app.text_input(key="shock_url").set_value("")
    app.text_input(key="shock_symbol").set_value("")
    next(button for button in app.button if button.label == "Verify and compare").click().run(timeout=20)
    assert not app.exception
    assert not app.error
    result = app.session_state.last_shock
    assert result["item"].text == claim
    assert result["decision"].status == "pending"
    assert result["before"] is result["after"]
    assert result["before_portfolio"] is result["after_portfolio"]
    assert any(heading.value == "Pending · TCS" for heading in app.subheader)


def test_market_shock_verifies_custom_wording_and_keeps_price_snapshot(monkeypatch):
    monkeypatch.setenv("PW_MODE", "replay")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)
    app.selectbox[0].set_value("HDFCBANK").run(timeout=20)
    app.text_area(key="shock_text").set_value(
        "Reserve Bank of India reduced the policy repo rate by 50 bps to 5.5 percent on 6 June 2025."
    )
    next(button for button in app.button if button.label == "Verify and compare").click().run(timeout=20)
    assert not app.exception
    assert not app.error
    result = app.session_state.last_shock
    assert result["decision"].status == "verified"
    assert result["decision"].evidence[0].publisher == "Reserve Bank of India"
    before, after = result["before"].forecast, result["after"].forecast
    assert before.snapshot_id == after.snapshot_id
    assert after.parent_id == before.id
    assert after.probability < before.probability
    assert result["after_portfolio"]["cash_weight"] > result["before_portfolio"]["cash_weight"]
    assert any(heading.value == "Verified · HDFCBANK" for heading in app.subheader)
