# PromptWaves Research Desk

A research desk for comparing Indian equities, tracing analyst arguments to evidence, and exploring a simulated portfolio. The app has no brokerage connection. Forecasts and stress scenarios are educational estimates.

## Quickstart

Use Python 3.11 or newer. Run these commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PW_MODE=replay python -m promptwaves --symbol HDFCBANK
```

The command prints JSON with the active mode, evidence snapshot, forecast, and paper portfolio. Pass `--shock` to return a before-and-after comparison. Use `--url` with a shock to supply an optional source link.

```sh
PW_MODE=replay python -m promptwaves --symbol HDFCBANK \
  --shock "RBI lowered the repo rate by 50 bps to 5.5% on 6 June 2025."
```

Replay works offline after dependency installation. It combines archived source passages with explicitly synthetic closing prices. The desk falls back to replay when either live credential is missing.

### Optional localhost dashboard

```sh
PW_MODE=replay python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8765
```

Open [localhost:8765](http://127.0.0.1:8765/). Streamlit clears session history and forecasts when the session ends. Use **Download session JSON** to keep the comparison.

## Configuration

Set values in the server environment or as top-level entries in Streamlit deployment secrets. The empty `.env.example` contains zero credentials. The app reads its process environment.

| Variable | Default or purpose |
| --- | --- |
| `PW_MODE` | `live` when both credentials are present, or `replay` to force offline operation |
| `PW_MODEL_API_KEY`, `PW_DATA_API_KEY` | Server credentials for the model and market data |
| `PW_MODEL`, `PW_MODEL_BASE_URL` | `gpt-4.1-mini` and `https://api.openai.com/v1`; configurable OpenAI-compatible endpoint |
| `PW_DATA_PROVIDER` | `alphavantage`, latest available daily adjusted closes where entitled |
| `PW_BENCHMARK_SYMBOL` | `NIFTYBEES.BSE`, the live ETF benchmark proxy |
| `PW_WATCHLIST` | JSON array of 1–12 objects with unique `symbol` values, plus `name` and `sector`. Defaults to TCS, INFY and HDFCBANK. |
| `PW_REPLAY_FILE` | Path to a replacement synthetic catalog. Use [the bundled example](promptwaves/data/replay.json) as the schema. |
| `PW_EVIDENCE_FILE` | Path to an operator-curated live evidence registry. See below. |
| `PW_FORECAST_POLICY` | JSON object overriding horizon, minimum training windows, missing calendar gap limit, probability bounds, policy age and sector sensitivities. |
| `PW_LIVE_RUN_LIMIT`, `PW_LIVE_RUN_WINDOW_SECONDS` | Default 3 live operations per 60 seconds per server process. |
| `PW_STARTING_CASH` | ₹100,000 paper balance |
| `PW_POSITION_CAP`, `PW_SECTOR_CAP` | 0.25 and 0.40 |
| `PW_DRAWDOWN_TRIGGER`, `PW_CASH_FLOOR` | 0.10 and 0.65 |
| `PW_SIZING_PROBABILITY_FLOOR`, `PW_SIZING_SCALE` | 0.50 and 2. Proposed weight is the configured scale times the probability above the floor. |

For Streamlit Community Cloud, use this repository's `main` branch with `app.py` as the entrypoint. Set `PW_MODE = "replay"` in the deployment secrets to publish a credential-free demo. Enable live data only with a provider entitlement covering your deployment. Latest daily closes may be delayed or stale, and unsupported or unavailable symbols can produce an abstention. Confirm the configured provider's ticker and ETF benchmark mapping before interpreting live results.

A forecast policy override can be as small as `{"horizon": 10, "repo_sensitivity_by_sector": {}}`. The default sector sensitivity is 0.001 probability per basis point for Banking. This is a scenario assumption. Set the sector map to an empty object to disable the adjustment, or provide documented coefficients for your sectors.

### Live evidence registry

Set `PW_EVIDENCE_FILE` to a JSON array of reviewed records. Each record includes a unique `id`, `publisher`, `kind`, `scope`, an HTTPS `url`, timezone-aware `published_at` and `retrieved_at`, `locator`, `excerpt`, and a string-valued `facts` object. For RBI policy changes, set scope to `IN` and specify `metric` as `policy repo rate`, `period` as the ISO event date, `change_bps` as a signed integer string, `value` as the resulting rate, and `unit` as `percent`. Use an official RBI source for those records.

The operator supplies the registry. The verifier checks recognized claims against the curated records and never fetches submitted links. Live Market Shock can use a record that became available after the session opened while its price snapshot remains frozen. Server applications can advance marks explicitly with `Desk.refresh()`. Forecast versions remain available for export, and failed refreshes preserve prior prices as stale.

## How a run works

- **Research and sources.** A frozen snapshot pairs dated, comparable closes for the stock and a benchmark with source records. Each record carries an ID, publisher, scope, canonical URL when available, timestamps, passage locator, excerpt, provenance and freshness. Structured facts retain the metric and basis where available. Source details live in the evidence panel.
- **Evidence and debate.** Bull, Bear and Skeptic produce separate briefs and a bounded round of rebuttals. The Judge summarizes the disagreement and records a forecast or abstains. Source passages are rendered from accepted record IDs. Replay is deterministic and labeled. The provider receives bounded evidence fields and cannot use app credentials or invoke tools.
- **Forecasting and evaluation.** The event is whether the stock's close-to-close return exceeds its benchmark over the configured horizon, 20 observed sessions by default. The versioned forecast stores its snapshot, issue time, horizon, evidence IDs and probability. A price-only reference uses past observations. Walk-forward scoring uses Brier loss on resolved outcomes and reports the sample and reference. Replay scores describe synthetic prices. Live history diagnostics use the provider's current adjusted-price series and can detect a session missing from either individual series when the other contains it. Sessions absent from both series require an external exchange calendar.
- **Paper portfolio.** The application applies long-only sizing, position and sector limits, a cash balance and a high-water mark. A drawdown breach blocks added equity risk and applies the configured cash floor in the simulation. Sector stress marks the same positions under hypothetical shocks and itemizes their contribution to NAV.
- **Market Shock.** Presets populate editable fields. Every submit goes through the same verification path. Supported facts can produce a linked forecast version using the same prices. Pending and quarantined submissions leave the forecast and portfolio unchanged. Repeated submissions are grouped. A URL supplied by the user is a provenance hint and cannot independently verify a claim.

## Sources and limitations

- Trading-session marks use the configured provider in live mode. Check the market snapshot for its latest timestamp and freshness. Replay histories are generated for demonstration. The benchmark is a research proxy. The synthetic banking series was chosen to demonstrate how the sizing rule changes cash exposure after an accepted policy item. [Alpha Vantage daily adjusted series](https://www.alphavantage.co/documentation/#dailyadj)
- Curated issuer disclosures supply a small set of dated company facts. The app links to the original release and passage. Historical records supply context and are not a current issuer announcement feed.
- The June 6, 2025 RBI policy release supplies the default replay example. A configured live registry can supply other dated RBI increases or cuts. Unrecognized submissions remain pending. [RBI policy release](https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=60604)
- Text that resembles embedded execution instructions is flagged and isolated. Downstream analysis only receives application-owned evidence. A pending decision means the app lacks corroboration for the claim.
- AI coding assistance was provided by OpenAI Codex and its subagents.

## Two-minute judge walkthrough

1. Select **HDFC Bank** in **Research** and read the forecast target and current data mode.
2. Open **Evidence & Debate**, expand a source, and compare the three analysts' briefs and the Judge's view.
3. Open **Market Shock**, prefill the RBI scenario, edit the wording and submit. Inspect the archival citation and the linked before-and-after forecast.
4. Paste a new unsupported claim. Inspect why it is pending and compare the unchanged forecast and holdings. Try the isolated instruction example and repeat a submission to show deduplication.
5. Finish in **Paper Portfolio** by applying a hypothetical sector shock and inspecting its effect on NAV and the risk trigger.

## Verification

| Replay submission | Observed result |
| --- | --- |
| RBI rate cut in independent wording, with the URL omitted | Verified from the archived RBI passage. HDFC Bank's estimate moved from 56.25% to 51.25%, its paper allocation fell from 12.50% to 2.50%, and portfolio NAV stayed at ₹100,000 on the same prices. |
| Unsupported claim about international payment services | Pending with no citation. Forecast and portfolio stayed unchanged. |
| Synthetic embedded instruction, submitted twice | Quarantined, then grouped as a duplicate on the second submission. |

Run the test suite locally.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite passed **48 tests**, including the headless command and Streamlit workflow, evidence verification, stale prices, forecast resolution, and portfolio rules. Live model and market-data handlers were exercised with test stubs. Real service credentials and a hosted deployment were outside this verification.
