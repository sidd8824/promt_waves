import json
from datetime import date, datetime, timedelta

from urllib.error import URLError

import pytest

from promptwaves import sources
from promptwaves.contracts import Company, ShockInput


COMPANY = Company(symbol="HDFCBANK", name="HDFC Bank", sector="Financials")
RBI_URL = sources.PRESETS["RBI policy cut · historical"].url


@pytest.fixture
def snapshot():
    return sources.load_snapshot(COMPANY, "replay", "")


def test_presets_match_their_verification_paths(snapshot):
    decisions = {
        name: sources.verify_shock(item, snapshot)
        for name, item in sources.PRESETS.items()
    }
    assert {decision.status for decision in decisions.values()} == {"verified", "pending", "quarantined"}
    verified = next(decision for decision in decisions.values() if decision.status == "verified")
    assert verified.evidence[0].url == RBI_URL
    assert verified.evidence[0].facts["period"] == "2025-06-06"
    assert all(not item.evidence for item in decisions.values() if item.status != "verified")


def test_new_authoritative_paraphrase_and_preset_share_the_evidence_id(snapshot):
    item = ShockInput(text="Reserve Bank of India lowered the policy repo rate by 50 bps to 5.5 percent on 6 June 2025.")
    fresh = sources.verify_shock(item, snapshot)
    preset = sources.verify_shock(sources.PRESETS["RBI policy cut · historical"], snapshot)
    assert item.text not in {item.text for item in sources.PRESETS.values()}
    assert fresh.status == "verified"
    assert fresh.evidence == preset.evidence
    assert fresh.fingerprint == preset.fingerprint


@pytest.mark.parametrize("text", [
    "On June 6, 2024 RBI cut the repo rate by 50bps to 5.5%.",
    "On June 6, 2025 RBI cut the repo rate by 55bps to 5.5%.",
    "On June 6, 2025 RBI cut the repo rate by 50bps to 5.25%.",
    "On June 6, 2025 RBI raised the repo rate by 50bps to 5.5%.",
    "On June 6, 2025 RBI cut the repo rate by 50bps to 5.5% and guaranteed a bank rally.",
    "Riverglass declared that every board member plans to resign tomorrow.",
])
def test_partial_or_unsupported_claim_does_not_become_evidence(snapshot, text):
    decision = sources.verify_shock(ShockInput(text=text, url=RBI_URL), snapshot)
    assert decision.status == "pending"
    assert decision.evidence == []


def test_valid_claim_with_unrelated_or_credentialed_link_is_pending(snapshot):
    item = sources.PRESETS["RBI policy cut · historical"]
    for url in ("https://example.org", RBI_URL.replace("www.", "example.org@www.")):
        decision = sources.verify_shock(item.model_copy(update={"url": url}), snapshot)
        assert decision.status == "pending"


def test_forwarded_copy_and_normalized_headline_group(snapshot):
    original = ShockInput(text="Riverglass forecasts unusual volume.")
    copy = ShockInput(text="FWD: RIVERGLASS    forecasts unusual volume")
    assert sources.verify_shock(original, snapshot).fingerprint == sources.verify_shock(copy, snapshot).fingerprint


def test_excerpt_validation_checks_ids_and_the_full_passage(snapshot):
    record = next(item for item in snapshot.evidence if item.kind == "filing")
    assert sources.validate_excerpt(record.id, record.excerpt, snapshot.evidence)
    assert not sources.validate_excerpt("nonexistent", record.excerpt, snapshot.evidence)
    assert not sources.validate_excerpt(record.id, record.excerpt.replace("188.3", "199.9"), snapshot.evidence)
    assert not sources.validate_excerpt(record.id, record.excerpt, [record, record])


def test_live_without_cached_provider_never_uses_synthetic_prices(monkeypatch):
    monkeypatch.setattr(sources, "_live_cache", {})

    def fail(*args):
        raise URLError("offline")

    monkeypatch.setattr(sources, "_request_series", fail)
    actual = sources.load_snapshot(COMPANY, "live", "alphavantage", "fixture-key")
    assert actual.mode == "live"
    assert not actual.prices
    assert all(not record.synthetic for record in actual.evidence)
    assert "no matched prices" in actual.status


def test_stale_cache_preserves_source_retrieval_time(monkeypatch):
    now = datetime.now(sources.IST)
    retrieved = now - timedelta(hours=1)
    day = now.date() - timedelta(days=1)
    key_id = sources._digest("fixture-key")
    monkeypatch.setattr(sources, "_live_cache", {
        (key_id, "HDFCBANK.BSE"): (retrieved, {day: 920.0}),
        (key_id, "NIFTYBEES.BSE"): (retrieved - timedelta(minutes=5), {day: 242.2}),
    })
    calls = []

    def fail(symbol, api_key):
        calls.append(symbol)
        raise URLError("offline")

    monkeypatch.setattr(sources, "_request_series", fail)
    actual = sources.load_snapshot(COMPANY, "live", "alphavantage", "fixture-key")
    assert actual.prices[0].session == day
    assert "stale" in actual.status
    marks = [record for record in actual.evidence if record.kind == "price"]
    assert {record.freshness for record in marks} == {"stale"}
    assert {record.retrieved_at for record in marks} == {retrieved, retrieved - timedelta(minutes=5)}
    assert {record.published_at.date() for record in marks} == {day}
    assert len(calls) == 4


def test_replay_has_explicit_synthetic_price_provenance_and_no_future_data(snapshot):
    assert snapshot.mode == "replay"
    assert snapshot.prices[-1].session == date(2025, 6, 6)
    marks = [record for record in snapshot.evidence if record.kind == "price"]
    assert len(marks) == 2
    assert all(record.synthetic and record.freshness == "historical" for record in marks)
    assert all(record.published_at <= snapshot.as_of for record in marks)


def test_configurable_replay_catalog_uses_its_models_and_presets(tmp_path):
    catalog = json.loads((sources.DATA_DIR / "replay.json").read_text())
    catalog["label"] = "Operator synthetic benchmark"
    catalog["stocks"]["HDFCBANK"]["initial"] = 1234
    catalog["presets"] = {"New text": {"text": "Unconfirmed report from an unseen source."}}
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    configured = sources.load_snapshot(COMPANY, "replay", "", replay_path=str(path))
    assert configured.benchmark == catalog["label"]
    assert configured.prices[0] != sources.load_snapshot(COMPANY, "replay", "").prices[0]
    assert all(record.synthetic for record in configured.evidence if record.kind == "price")
    assert list(sources.load_presets(str(path))) == ["New text"]


def test_registry_rate_increase_uses_current_market_snapshot_availability(tmp_path, snapshot):
    # The timestamps provide an explicit test envelope for an authentic resolution.
    path = tmp_path / "registry.json"
    record = {
        "id": "rbi-test-rate-rise",
        "publisher": "Reserve Bank of India", "kind": "macro", "scope": "IN",
        "url": "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=53832",
        "published_at": "2022-06-08T12:00:00+05:30", "retrieved_at": "2022-06-08T12:01:00+05:30",
        "locator": "Decision · 8 June 2022 statement",
        "excerpt": "Increase the policy repo rate under the liquidity adjustment facility (LAF) by 50 basis points to 4.90 per cent",
        "facts": {"metric": "policy repo rate", "period": "2022-06-08", "change_bps": "50",
                  "value": "4.90", "unit": "percent"},
    }
    path.write_text(json.dumps([record]))
    item = ShockInput(text="RBI raised the repo rate by 50 bps to 4.9% on 8 June 2022.")
    live = snapshot.model_copy(update={"mode": "live", "as_of": datetime(2022, 6, 8, 15, 30, tzinfo=sources.IST)})
    early = live.model_copy(update={"as_of": datetime(2022, 6, 8, 12, tzinfo=sources.IST)})
    assert sources.verify_shock(item, live).status == "pending"
    assert sources.verify_shock(item, snapshot, registry_path=str(path)).status == "pending"
    assert sources.verify_shock(item, early, registry_path=str(path)).status == "pending"
    decision = sources.verify_shock(item, live, registry_path=str(path))
    assert decision.status == "verified"
    assert decision.evidence[0].facts["availability"] == "registry"
    assert decision.evidence[0].facts["change_bps"] == "50"
    wrong_direction = item.model_copy(update={"text": item.text.replace("raised", "cut")})
    assert sources.verify_shock(wrong_direction, live, registry_path=str(path)).status == "pending"
    record["url"] = "https://rbi.org.in.example.test/false-release"
    path.write_text(json.dumps([record]))
    with pytest.raises(ValueError, match="curated evidence registry"):
        sources.verify_shock(item, live, registry_path=str(path))


def test_live_adapter_reports_known_unpaired_sessions(monkeypatch):
    monkeypatch.setattr(sources, "_live_cache", {})
    now = datetime.now(sources.IST)
    yesterday = now.date() - timedelta(days=1)
    gap = yesterday - timedelta(days=1)
    prior = gap - timedelta(days=1)

    def series(symbol, api_key):
        if symbol == "OPERATORETF.BSE":
            return {prior: 100.0, gap: 101.0, yesterday: 102.0}
        return {prior: 987.0, yesterday: 994.0}

    monkeypatch.setattr(sources, "_request_series", series)
    snapshot = sources.load_snapshot(
        COMPANY, "live", "alphavantage", "fixture-key", benchmark_symbol="OPERATORETF.BSE"
    )
    assert snapshot.benchmark == "OPERATORETF.BSE"
    assert snapshot.missing_sessions == [gap]
    assert [record.session for record in snapshot.prices] == [prior, yesterday]
