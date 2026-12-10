from datetime import datetime, timedelta, timezone

import pytest

from promptwaves.contracts import Company, Evidence, PriceRow, Snapshot
from promptwaves.forecast import _Selection, _valid_selection, analyze, resolve_outcome


START = datetime(2025, 4, 1, tzinfo=timezone.utc)


def _snapshot(days=41, mode="replay"):
    rows = []
    session = START.date()
    while len(rows) < days:
        if session.weekday() < 5:
            stock = 100 + len(rows)
            rows.append(PriceRow(session=session, stock=stock, benchmark=100))
        session += timedelta(days=1)
    as_of = datetime.combine(rows[-1].session, START.time(), timezone.utc)
    evidence = Evidence(
        id="close", publisher="Test provider", kind="price", scope="BANK",
        locator="Daily closes", excerpt="Paired observations.", retrieved_at=as_of,
        synthetic=mode == "replay", freshness="historical" if mode == "replay" else "delayed",
    )
    return Snapshot(
        id=f"snapshot-{days}", mode=mode,
        company=Company(symbol="BANK", name="Test Bank", sector="Banking"),
        benchmark="BENCH", as_of=as_of, prices=rows, evidence=[evidence], status="Test",
    )


def _policy(snapshot, status="verified", days_old=0):
    date = snapshot.as_of - timedelta(days=days_old)
    return Evidence(
        id="repo-release", publisher="Test authority", kind="macro", scope="IN",
        locator="Policy decision", excerpt="Reduced the repo rate by 50 basis points.",
        retrieved_at=snapshot.as_of, published_at=date, verification=status,
        facts={"metric": "policy repo rate", "change_bps": "-50", "period": date.date().isoformat()},
    )


def test_evaluation_uses_completed_prior_windows():
    snapshot = _snapshot()
    baseline = analyze(snapshot)
    assert baseline.forecast.probability == 0.75
    assert baseline.evaluation["resolved"] == 1
    assert baseline.evaluation["brier"] == pytest.approx(1 / 9, abs=1e-6)
    assert baseline.evaluation["reference_brier"] == .25

    future = PriceRow(session=snapshot.as_of.date() + timedelta(days=1), stock=1, benchmark=100)
    with_future_data = analyze(snapshot.model_copy(update={"prices": [*snapshot.prices, future]}))
    assert with_future_data.forecast.probability == baseline.forecast.probability
    assert with_future_data.evaluation == baseline.evaluation


def test_verified_policy_creates_linked_version_and_pending_policy_has_no_effect():
    snapshot = _snapshot()
    before = analyze(snapshot)
    after = analyze(snapshot, [_policy(snapshot)], before)
    assert after.forecast.probability == pytest.approx(before.forecast.probability - .05)
    assert after.forecast.parent_id == before.forecast.id
    assert after.forecast.snapshot_id == before.forecast.snapshot_id
    assert "repo-release" in after.forecast.evidence_ids
    for withheld_status in ("pending", "quarantined"):
        withheld = analyze(snapshot, [_policy(snapshot, withheld_status)], before)
        assert withheld.forecast.probability == before.forecast.probability
        assert "repo-release" not in withheld.forecast.evidence_ids


def test_live_ignores_old_policy_and_abstains_when_prices_are_stale():
    snapshot = _snapshot(mode="live")
    baseline = analyze(snapshot)
    old_policy = analyze(snapshot, [_policy(snapshot, days_old=8)])
    assert old_policy.forecast.probability == baseline.forecast.probability
    stale_price = snapshot.evidence[0].model_copy(update={"freshness": "stale"})
    stale = analyze(snapshot.model_copy(update={"evidence": [stale_price]}))
    assert stale.forecast.probability is None


def test_insufficient_history_has_no_score_and_resolution_requires_whole_horizon():
    forecast = analyze(_snapshot())
    assert analyze(_snapshot(20)).forecast.probability is None
    assert analyze(_snapshot(20)).evaluation["brier"] is None
    assert resolve_outcome(forecast.forecast, _snapshot(60)) is None
    assert resolve_outcome(forecast.forecast, _snapshot(61)) == 1
    later = _snapshot(61)
    tied_prices = [row.model_copy(update={"stock": row.benchmark}) for row in later.prices]
    assert resolve_outcome(forecast.forecast, later.model_copy(update={"prices": tied_prices})) == 0


@pytest.mark.parametrize("angle,refs", [
    ("fundamentals", ["close"]),
    ("market", ["invented"]),
    ("market", ["close", "close"]),
])
def test_model_selection_fails_closed_for_bad_sources(angle, refs):
    snapshot = _snapshot()
    with pytest.raises(ValueError):
        _valid_selection(_Selection(angle=angle, evidence_ids=refs), {"close": snapshot.evidence[0]})


def test_live_decision_uses_bounded_rounds_and_validates_final_sources(monkeypatch):
    from promptwaves import forecast as module

    calls = []

    def valid_call(self, task, data, schema):
        calls.append(task)
        assert all("excerpt" in evidence for evidence in data["evidence"])
        if schema is module._Judge:
            assert len(data["briefs"]) == len(data["rebuttals"]) == 3
            return schema(
                strongest_upside="market", strongest_downside="timing",
                evidence_ids=["close"],
            )
        return schema(angle="market", evidence_ids=["close"])

    # Timing was not substantively debated, so a valid-looking judge citation fails closed.
    monkeypatch.setattr(module._Model, "call", valid_call)
    snapshot = _snapshot(mode="live")
    replay = analyze(snapshot, model="test-model", api_key="test-key")
    assert "deterministic" in replay.model_status
    assert len(calls) == 7

    def grounded_call(self, task, data, schema):
        if schema is module._Judge:
            return schema(
                strongest_upside="market", strongest_downside="market",
                evidence_ids=["close"],
            )
        return valid_call(self, task, data, schema)

    monkeypatch.setattr(module._Model, "call", grounded_call)
    live = analyze(snapshot, model="test-model", api_key="test-key")
    assert "7 validated" in live.model_status
    assert [brief.role for brief in live.briefs] == ["Bull", "Bear", "Skeptic"]
    assert live.forecast.evidence_ids == ("close",)
