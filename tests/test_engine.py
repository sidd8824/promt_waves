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


def test_configurable_headless_replay_and_symbol_guard(monkeypatch, capsys):
    import json
    import sys

    import pytest

    from promptwaves.__main__ import main

    monkeypatch.setenv("PW_MODE", "replay")
    monkeypatch.setenv("PW_WATCHLIST", '[{"symbol":"TCS","name":"TCS","sector":"IT"}]')
    monkeypatch.setenv("PW_FORECAST_POLICY", '{"horizon":10}')
    monkeypatch.setenv("PW_SIZING_SCALE", "1.5")
    settings = get_settings()
    assert settings.forecast_policy.horizon == 10
    assert settings.limits.sizing_scale == 1.5
    desk = start(settings)
    with pytest.raises(ValueError, match="must match"):
        desk.submit("TCS", ShockInput(text="Unverified item", symbol="INFY"))
    assert desk.history == []

    monkeypatch.setattr(sys, "argv", ["promptwaves", "--shock", "An unsupported claim."])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "replay"
    assert result["comparison"]["decision"]["status"] == "pending"
    assert result["comparison"]["after"]["forecast"]["horizon"] == 10
    assert result["comparison"]["after"] == result["comparison"]["before"]


def test_live_registry_and_failed_refresh_preserve_lineage(monkeypatch, tmp_path):
    from datetime import datetime, timedelta
    import json

    import pytest

    from promptwaves import engine, sources
    from promptwaves.forecast import _Model

    monkeypatch.setenv("PW_MODE", "live")
    monkeypatch.setenv("PW_WATCHLIST", '[{"symbol":"HDFCBANK","name":"HDFC Bank","sector":"Banking"}]')
    monkeypatch.setenv("PW_DATA_API_KEY", "test-data-key")
    monkeypatch.setenv("PW_MODEL_API_KEY", "test-model-key")
    monkeypatch.setenv("PW_BENCHMARK_SYMBOL", "BENCH.BSE")
    monkeypatch.setenv("PW_FORECAST_POLICY", '{"horizon":10,"repo_sensitivity_by_sector":{"Banking":0.002}}')
    monkeypatch.setattr(engine, "_reserve_live_run", lambda settings: None)
    def unavailable(*args):
        raise OSError("mock outage")

    monkeypatch.setattr(_Model, "call", unavailable)
    now = datetime(2026, 12, 10, 14, tzinfo=sources.IST)

    class ControlledDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(engine, "datetime", ControlledDateTime)
    monkeypatch.setattr(sources, "datetime", ControlledDateTime)
    sessions = sorted(
        now.date() - timedelta(days=offset)
        for offset in range(1, 100)
        if (now.date() - timedelta(days=offset)).weekday() < 5
    )
    monkeypatch.setattr(sources, "_load_live_series", lambda symbol, key: (
        now, {
            day: 100 + 0.02 * index + 6 * (index % 22 >= 10)
            if symbol == "HDFCBANK.BSE" else 100
            for index, day in enumerate(sessions)
        }, False,
    ))
    event_date = now.date().isoformat()
    registry = tmp_path / "evidence.json"
    registry.write_text("[]")
    monkeypatch.setenv("PW_EVIDENCE_FILE", str(registry))
    desk = start(get_settings())
    now += timedelta(minutes=5)
    registry.write_text(json.dumps([{
        "id": "registry-policy", "publisher": "Reserve Bank of India", "kind": "macro", "scope": "IN",
        "url": "https://www.rbi.org.in/test-fixture",
        "published_at": (now - timedelta(seconds=10)).isoformat(),
        "retrieved_at": (now - timedelta(seconds=5)).isoformat(),
        "locator": "Fixture", "excerpt": "Policy repo rate increased by 35 bps to 5.85%.",
        "facts": {"metric": "policy repo rate", "period": event_date, "change_bps": "35",
                  "value": "5.85", "unit": "percent"},
    }]))
    symbol = "HDFCBANK"
    result = desk.submit(symbol, ShockInput(text=f"RBI raised the repo rate by 35 bps to 5.85% on {event_date}."))
    assert result["decision"].status == "verified"
    assert result["decision"].evidence[0].published_at > desk.snapshots[symbol].as_of
    assert result["after"].forecast.probability == pytest.approx(result["before"].forecast.probability + .07)
    assert result["after"].forecast.snapshot_id == result["before"].forecast.snapshot_id
    previous = result["after"].forecast.id
    monkeypatch.setattr(sources, "_load_live_series", lambda *_: (now, {}, True))
    desk.refresh()
    current = desk.analyses[symbol].forecast
    assert current.parent_id == previous
    assert previous in desk.forecast_versions
    assert current.probability is None
    assert desk.snapshots[symbol].prices
    assert "stale" in desk.snapshots[symbol].status
    assert desk.portfolio["nav"] == result["after_portfolio"]["nav"]
