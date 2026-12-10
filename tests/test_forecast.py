from datetime import datetime, time, timedelta, timezone

import pytest

from promptwaves.contracts import Company, Evidence, ForecastPolicy, PriceRow, Snapshot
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
    as_of = datetime.combine(rows[-1].session, time(11), timezone.utc)
    evidence = [
        Evidence(
            id=ref, publisher="Test provider", kind="price", scope=scope,
            locator="Daily closes", excerpt="Paired observations.", retrieved_at=as_of,
            published_at=as_of, facts={"period": rows[-1].session.isoformat(), "value": str(value)},
            synthetic=mode == "replay", freshness="historical" if mode == "replay" else "delayed",
        )
        for ref, scope, value in [
            ("close", "BANK", rows[-1].stock), ("index-close", "BENCH", rows[-1].benchmark),
        ]
    ]
    return Snapshot(
        id=f"snapshot-{days}", mode=mode,
        company=Company(symbol="BANK", name="Test Bank", sector="Banking"),
        benchmark="BENCH", as_of=as_of, prices=rows, evidence=evidence, status="Test",
    )


def _policy(snapshot, status="verified", days_old=0):
    date = snapshot.as_of - timedelta(days=days_old)
    return Evidence(
        id="repo-release", publisher="Test authority", kind="macro", scope="IN",
        locator="Policy decision", excerpt="Reduced the repo rate by 50 basis points.",
        retrieved_at=snapshot.as_of, published_at=date, verification=status,
        freshness="historical" if snapshot.mode == "replay" else "fresh",
        facts={"metric": "policy repo rate", "change_bps": "-50", "value": "5.50",
               "period": date.date().isoformat()},
    )


def test_evaluation_uses_completed_prior_windows():
    snapshot = _snapshot(61)
    baseline = analyze(snapshot)
    assert baseline.forecast.probability == 0.8
    assert baseline.evaluation["resolved"] == 1
    assert baseline.evaluation["brier"] == pytest.approx(1 / 16, abs=1e-6)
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
    stale = analyze(snapshot.model_copy(update={"evidence": [stale_price, snapshot.evidence[1]]}))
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
    assert live.forecast.evidence_ids == ("close", "index-close")


def test_custom_policy_uses_validated_magnitude_and_exact_sector():
    snapshot = _snapshot()
    policy = ForecastPolicy(horizon=10, repo_sensitivity_by_sector={" banking ": .002})
    event = _policy(snapshot)
    event = event.model_copy(update={"facts": {**event.facts, "change_bps": "-37"}})
    before = analyze(snapshot, policy=policy)
    after = analyze(snapshot, [event], before, policy=policy)
    assert after.forecast.horizon == 10
    assert after.evaluation["scenario_adjustment_pp"] == pytest.approx(-7.4)
    assert before.evaluation["price_baseline"] == after.evaluation["price_baseline"]


def test_live_resolution_starts_after_issue_and_keeps_mode_separate():
    snapshot = _snapshot(mode="live")
    forecast = analyze(snapshot, issued_at=snapshot.as_of).forecast
    assert forecast.start_session is None
    assert forecast.start_after_issue
    assert resolve_outcome(forecast, _snapshot(61, "live")) is None
    later = _snapshot(62, "live")
    assert resolve_outcome(forecast, later) == 1
    assert resolve_outcome(forecast, later.model_copy(update={"mode": "replay"})) is None
    missing_first_close = later.model_copy(update={
        "prices": [row for row in later.prices if row.session != later.prices[41].session],
        "missing_sessions": [later.prices[41].session],
    })
    assert resolve_outcome(forecast, missing_first_close) is None


def test_rejects_ambiguous_duplicate_ids_and_future_dated_or_foreign_evidence():
    snapshot = _snapshot()
    event = _policy(snapshot)
    future = event.model_copy(update={
        "published_at": None, "id": "future",
        "facts": {**event.facts, "published_date": (snapshot.as_of.date() + timedelta(days=1)).isoformat()},
    })
    foreign = event.model_copy(update={"scope": "US", "id": "foreign"})
    analysis = analyze(snapshot, [event, event, future, foreign])
    assert analysis.evaluation["scenario_adjustment_pp"] == 0.0
    assert not {"repo-release", "future", "foreign"} & set(analysis.forecast.evidence_ids)


def test_missing_matched_session_invalidates_historical_window():
    snapshot = _snapshot(61)
    missing = snapshot.prices[30].session
    snapshot = snapshot.model_copy(update={
        "prices": [row for row in snapshot.prices if row.session != missing],
        "missing_sessions": [missing],
    })
    report = analyze(snapshot)
    assert report.evaluation["abstained"] == 3
    assert report.evaluation["training_windows"] == 2
    assert report.evaluation["unresolved"] == 0
    assert report.forecast.probability == .75


def test_price_records_must_match_both_closes():
    snapshot = _snapshot()
    stock, index = snapshot.evidence
    mismatched = index.model_copy(update={"facts": {**index.facts, "value": "99999"}})
    assert analyze(snapshot.model_copy(update={"evidence": [stock, mismatched]})).forecast.probability is None


def test_live_new_policy_is_checked_at_its_evidence_cutoff_with_prices_frozen():
    snapshot = _snapshot(mode="live")
    publication = snapshot.as_of + timedelta(hours=1)
    retrieval = publication + timedelta(minutes=1)
    event = _policy(snapshot).model_copy(update={
        "published_at": publication, "retrieved_at": retrieval,
    })
    before = analyze(snapshot)
    too_early = analyze(snapshot, [event], before, evidence_as_of=publication)
    after = analyze(snapshot, [event], before, evidence_as_of=retrieval)
    assert too_early.forecast.probability == before.forecast.probability
    assert after.forecast.probability == pytest.approx(before.forecast.probability - .05)
    assert after.forecast.snapshot_id == before.forecast.snapshot_id
    assert after.evaluation["price_baseline"] == before.evaluation["price_baseline"]
    assert event.id in after.forecast.evidence_ids
