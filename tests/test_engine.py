from promptwaves.contracts import ShockInput
from promptwaves.engine import get_settings, start
from promptwaves.sources import PRESETS


def test_replay_custom_missing_and_verified_paths(monkeypatch):
    monkeypatch.delenv("PW_MODEL_API_KEY", raising=False)
    monkeypatch.delenv("PW_DATA_API_KEY", raising=False)
    monkeypatch.setenv("PW_MODE", "live")
    settings = get_settings()
    assert settings.mode == "replay"
    desk = start(settings)
    symbol = "HDFCBANK"
    assert desk.analyses[symbol].forecast.probability is not None

    unseen = ShockInput(
        symbol=symbol,
        text="HDFC Bank allegedly suspended all international card settlements overnight.",
    )
    pending = desk.submit(symbol, unseen)
    assert pending["decision"].status == "pending"
    assert pending["decision"].evidence == []
    assert pending["after"] is pending["before"]
    assert pending["after_portfolio"] is pending["before_portfolio"]
    assert desk.submit(symbol, unseen)["duplicate"] is True
    assert len(desk.history) == 1

    verified = desk.submit(symbol, ShockInput(
        symbol=symbol,
        text="Reserve Bank of India lowered the policy repo rate by 50 bps to 5.5 percent on 6 June 2025.",
    ))
    assert verified["decision"].status == "verified"
    assert verified["decision"].evidence
    assert verified["before"].forecast.snapshot_id == verified["after"].forecast.snapshot_id
    assert verified["after"].forecast.parent_id == verified["before"].forecast.id
    assert verified["before"].forecast.probability != verified["after"].forecast.probability
    cases = [desk.submit(symbol, item.model_copy(update={"symbol": symbol}))
             for item in PRESETS.values()]
    assert next(case for case in cases if case["decision"].status == "verified")["duplicate"]
    quarantined = next(case for case in cases if case["decision"].status == "quarantined")
    assert quarantined["after"] is quarantined["before"]
    assert quarantined["after_portfolio"] is quarantined["before_portfolio"]
