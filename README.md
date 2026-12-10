# PromptWaves Research Desk

A Streamlit research desk for comparing three Indian equities, tracing analyst arguments to evidence, and exploring a simulated portfolio. The app has no brokerage connection. Forecasts and stress scenarios are educational estimates.

## Run locally

Use Python 3.11 or newer.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
```

Replay works offline after installing the dependencies. It shows dated, curated source excerpts alongside explicitly synthetic closing-price histories. Without both credentials, startup uses replay. Session history and forecasts reset when the viewer's Streamlit session ends. Download the JSON record before leaving if you want to reproduce the comparison.

## Configuration

Set values in the server environment or as top-level entries in Streamlit deployment secrets. The empty `.env.example` contains zero credentials. The app reads its process environment.

| Variable | Default or purpose |
| --- | --- |
| `PW_MODE` | `live` when both credentials are present, or `replay` to force offline operation |
| `PW_MODEL_API_KEY`, `PW_DATA_API_KEY` | Server credentials for the model and market data |
| `PW_MODEL`, `PW_MODEL_BASE_URL` | `gpt-4.1-mini` and `https://api.openai.com/v1`; configurable OpenAI-compatible endpoint |
| `PW_DATA_PROVIDER` | `alphavantage`, latest available daily adjusted closes where entitled |
| `PW_BENCHMARK_SYMBOL` | `NIFTYBEES.BSE`, the live ETF benchmark proxy |
| `PW_WATCHLIST` | JSON array of three unique objects with `symbol`, `name`, and `sector`; defaults to TCS, INFY, HDFCBANK |
| `PW_STARTING_CASH` | ₹100,000 paper balance |
| `PW_POSITION_CAP`, `PW_SECTOR_CAP` | 0.25 and 0.40 |
| `PW_DRAWDOWN_TRIGGER`, `PW_CASH_FLOOR` | 0.10 and 0.65 |

For Streamlit Community Cloud, use this repository and branch with `app.py` as the entrypoint. Set `PW_MODE = "replay"` in the deployment secrets to publish a credential-free demo. Enable live data only with a provider entitlement covering your deployment. Latest daily closes may be delayed or stale, and unsupported or unavailable symbols can produce an abstention. The live service admits up to three runs per minute per server process.

## How a run works

- **Research and sources.** A frozen snapshot pairs dated, comparable closes for the stock and a benchmark with source records. Each record carries an ID, publisher, scope, canonical URL when available, timestamps, passage locator, excerpt, provenance and freshness. Structured facts retain the metric and basis where available. Source details live in the evidence panel.
- **Evidence and debate.** Bull, Bear and Skeptic produce separate briefs and a bounded round of rebuttals. The Judge summarizes the disagreement and records a forecast or abstains. Source passages are rendered from accepted record IDs. Replay is deterministic and labeled. The provider receives bounded evidence fields and cannot use app credentials or invoke tools.
- **Forecasting and evaluation.** The event is whether the stock's close-to-close return exceeds its benchmark over 20 trading sessions. The versioned forecast stores its snapshot, issue time, horizon, evidence IDs and probability. A price-only reference uses past observations. Walk-forward scoring uses Brier loss on resolved outcomes and reports the sample and reference. Replay scores describe synthetic prices. They provide no evidence of real-world performance.
- **Paper portfolio.** The application applies long-only sizing, position and sector limits, a cash balance and a high-water mark. A drawdown breach blocks added equity risk and applies the configured cash floor in the simulation. Sector stress marks the same positions under hypothetical shocks and itemizes their contribution to NAV.
- **Market Shock.** Presets populate editable fields. Every submit goes through the same verification path. Supported facts can produce a linked forecast version using the same prices. Pending and quarantined submissions leave the forecast and portfolio unchanged. Repeated submissions are grouped. A URL supplied by the user is a provenance hint and cannot independently verify a claim.

## Sources and limitations

- Trading-session marks use the configured provider in live mode. Check the market snapshot for its latest timestamp and freshness. Replay histories are generated for demonstration. The benchmark is a research proxy. The synthetic banking series was chosen to demonstrate how the sizing rule changes cash exposure after an accepted policy item. [Alpha Vantage daily adjusted series](https://www.alphavantage.co/documentation/#dailyadj)
- Curated issuer disclosures supply a small set of dated company facts. The app links to the original release and passage. Historical records supply context and are not a current issuer announcement feed.
- The June 6, 2025 RBI policy release supplies an authoritative verification example. A matching policy item can be evaluated in the historical scenario. Unrecognized submissions remain pending because the desk does not corroborate arbitrary breaking news across the public web. [RBI policy release](https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=60604)
- Text that resembles embedded execution instructions is flagged and isolated. Downstream analysis only receives application-owned evidence. A pending decision means the app lacks corroboration for the claim.
- AI coding assistance was provided by OpenAI Codex and its subagents.

## Two-minute judge walkthrough

1. Select **HDFC Bank** in **Research** and read the forecast target and current data mode.
2. Open **Evidence & Debate**, expand a source, and compare the three analysts' briefs and the Judge's view.
3. Open **Market Shock**, prefill the RBI scenario, edit the wording and submit. Inspect the archival citation and the linked before-and-after forecast.
4. Paste a new unsupported claim. Inspect why it is pending and compare the unchanged forecast and holdings. Try the isolated instruction example and repeat a submission to show deduplication.
5. Finish in **Paper Portfolio** by applying a hypothetical sector shock and inspecting its effect on NAV and the risk trigger.


## Verification

The local replay judge flow was exercised in the browser. Entering the RBI fact in new wording and leaving the source URL blank resolved to the archived RBI passage. HDFC Bank’s replay estimate moved from 56.25% to 51.25%, its paper allocation fell from 12.50% to 2.50%, and portfolio NAV stayed at ₹100,000 because both runs used the same marks. An unsupported card-settlement allegation remained pending with no citation or change to either output. The synthetic instruction item was quarantined and a second submission was grouped as a duplicate.

Run `python -m pytest -q` to reproduce automated coverage for citations, feed decisions, stale prices, forecast leakage and resolution, portfolio rules, and the Streamlit judge path. Live model and market-data calls were tested with stubs. Real service credentials and a hosted deployment were unavailable for this verification.
