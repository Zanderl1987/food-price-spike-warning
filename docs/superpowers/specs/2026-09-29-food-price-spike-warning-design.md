# Food Price Spike Early Warning — Design

**Date:** 2026-09-29
**Status:** Approved 2026-09-29; amended the same day (live training dashboard §7b,
ALPS form §3, time indexing §4)
**Purpose:** Portfolio piece. A public repo with an honest model-vs-baseline result,
a writeup (a null result is acceptable), and a live page that scores its own
predictions against what actually happened.

## 1. Problem

Predict, for each WFP-monitored market and staple food, whether prices will move
into a **new** abnormal spike within the next 3 months.

- **Unit of prediction:** one series (market × commodity × price type × unit ×
  currency) in one month.
- **Spike definition:** WFP's Alert for Price Spikes (ALPS) indicator.
  ALPS = (actual price − expected seasonal-trend price) / σ of past residuals.
  Bands: normal < 0.25, stress 0.25–1, alert 1–2, crisis ≥ 2.
  (WFP technical guidance note, April 2014, ReliefWeb.)
- **Label (new spikes only):** for a series in *normal* or *stress* at month t,
  label = 1 if ALPS reaches *alert* or *crisis* in any of t+1, t+2, t+3; else 0.
  Series already in alert/crisis at t are not scored — predicting persistence
  there is trivial and would inflate results.
  A window counts as closed only when the series' country has data through t+3;
  until then the label is unknown.

## 2. Data

- **Source:** HDX dataset `global-wfp-food-prices` (keyless CKAN API), one CSV
  resource per calendar year named `Global WFP food prices {YYYY}`; resolve URLs
  via `package_show`, never hardcode resource IDs. Skip the stray `1900` resource.
  The older `wfp-food-prices` slug is frozen at 2021-08 and must not be used.
  Fetch logic is adapted from `consumer-goods-price-pipeline/wfp_food_prices_pipeline.py`.
- **License:** CC BY-IGO; attribution to WFP/HDX on the page and in the README.
- **Storage:** raw CSVs are never committed and never kept locally in bulk. CI
  re-fetches them each run, using the Actions cache; after the cache is warm, only the
  current and prior year are re-downloaded.
- **Cleaning rules:**
  - Drop `category == "non-food"`.
  - One row per series-month: prefer `priceflag == "actual"` over `aggregate`;
    drop `forecast` rows if present.
  - Series key includes `pricetype` (Retail/Wholesale), `unit` and `currency`,
    so unit or currency changes start a new series rather than corrupting one.
  - Missing months are not imputed.

## 3. Point-in-time ALPS (`alps.py`)

- For month t, fit the seasonal-trend regression **only on the series' data up to
  and including t−1**, predict t, and standardize the residual by σ of the fit
  residuals.
- **Regression form:** price level ~ intercept + linear month trend + 11
  calendar-month dummies (OLS); σ = residual standard deviation with
  ddof = number of parameters. This is the form described in secondary sources.
  The WFP technical note itself (ReliefWeb, April 2014) blocked automated access on
  2026-09-29, so this is **unconfirmed against the primary source**; the module
  docstring says so. If the note is obtained later, reconcile and re-run.
- ALPS at t is computed only if at least 30 of the prior 36 months are observed;
  otherwise it is missing.
- **Hindsight invariance is a hard requirement:** appending future months to a
  series must leave every earlier ALPS value bit-for-bit unchanged (tested).

## 4. Features (`features.py`)

**Time indexing:** t is the *data month*, the latest month of data the forecaster
has. Eligibility (band at t), the label window (t+1…t+3) and own-series features
all key on t. Countries' monthly data don't all land on HDX at the same moment, so
**neighbour and country features use month t−1**. That way a live forecast never
relies on another market's same-month row, which may not be published yet.
Historical publication dates are not recoverable. The measured publication lag
(how far HDX's latest month trails today, rounded up) is shown on the page and
feeds the freshness guard; it does not shift the label window.

| Group | Features |
|---|---|
| Own history | ALPS at t; ALPS change over 1, 2, 3 months; log price change over 1, 3, 6 months; months since last alert |
| Neighbours (t−1) | mean and max ALPS of the same commodity and price type in other markets within 250 km (haversine on lat/lon); share of the country's series in stress-or-worse |
| Currency (t−1) | country-month median of log(price / usdprice) over non-USD series → its 1- and 3-month log change, as of t−1 |
| Season | calendar month; commodity category |

## 5. Model and evaluation (`model.py`)

- **Model:** `xgboost.XGBClassifier(tree_method="hist")`; missing values are handled
  natively. Probabilities are calibrated with isotonic regression on the validation
  set.
- **Time split** (by prediction month t):

  | Set | Months | Use |
  |---|---|---|
  | Train | ≤ 2019-12 | fit |
  | Validation | 2020-01 … 2021-12 | hyperparameters, early stopping, calibration |
  | Test | 2022-01 … latest fully labeled month | scored once, at the end |

- **Baselines:** base rate; the rule "stress at t and ALPS rising over 1 month";
  logistic regression on the same features.
- **Metrics:** average precision (headline); precision in the top 5% of scored
  series-months; both reported overall and per test year.
- **Uncertainty:** block bootstrap over country × calendar-year blocks (1,000 resamples, paired across scorers) for 95% CIs, because labels share outcome months across consecutive t and markets within a country spike together; the report includes a paired CI for model AP minus rule AP.
- **Goal:** set only after measuring the base rate of new spikes. Success = model
  AP beats the rule's AP with non-overlapping 95% CIs. Otherwise the result is
  written up and published as a null result.
- **Sanity check:** a model trained on shuffled labels must score about the base
  rate (tested).

## 6. Repo layout

```
src/spikewarn/
  fetch.py     HDX → cleaned monthly series panel
  alps.py      point-in-time ALPS
  labels.py    new-spike labels
  features.py  feature panel with publication lag
  model.py     train/evaluate vs baselines, write models/ + eval report
  progress.py  run-state JSON + XGBoost live callback (dashboard backend)
  dashboard/   live.html + serve.py (live training dashboard)
  score.py     score current series with the frozen model; resolve past outcomes
  site.py      build static page
models/        committed model file + eval report (JSON + markdown)
tests/         offline, fixture-based
.github/workflows/weekly.yml, train.yml
```

Python ≥ 3.11; dependencies: pandas, numpy, requests, xgboost, scikit-learn,
huggingface_hub, pyarrow, pytest.

## 7. Deployment

**`weekly.yml`** (cron, Wednesdays):
1. Install → run tests. If tests fail, nothing is published.
2. Fetch; validate the expected columns and fail loudly on schema change.
3. ALPS → features → score. The prediction log key is
   (data month, series, model version), so writes are idempotent upserts:
   re-runs and no-new-data weeks create no duplicates.
4. Resolve outcomes for predictions whose 3-month window has closed.
5. Push the prediction log to a public HF dataset (secret `HF_TOKEN`); build the
   site; deploy to GitHub Pages.
6. Freshness guard: the page shows "data through" and "last run" dates; the job
   fails if the latest data month is more than 3 months old.

Any failure before step 5 means no publish.

**`train.yml`** (`workflow_dispatch` only): train, write `models/` and the eval
report, open a PR. The live model is only changed by a reviewed PR, so the live
scorecard can't be contaminated by refitting on graded outcomes. Model version =
training date + short commit SHA.

**Page:** Leaflet map of scored markets colored by risk; top-risk table (country,
market, commodity, current ALPS band, calibrated risk %); scorecard (live AP and
top-5% precision next to test-set values, filling in as outcomes resolve);
methods summary linking the README writeup; WFP/HDX attribution.

## 7b. Live training dashboard

Added 2026-09-29 at the user's request: an interactive page for watching metrics
update in real time while the model trains.

- **Mechanism:** this reuses the ShippingDataPipeline pattern (`src/ml/*/train.py`
  + `live.html`). Training writes `runs/<run_id>/progress.json`, replaced atomically
  and throttled to at most 2 writes/s. A static page polls it every second and
  redraws Chart.js charts. `python -m spikewarn.model --live` also starts a
  local `http.server` on port 8765 serving `runs/` and prints the URL. `runs/` is
  gitignored.
- **Panels:**
  - status line (stage, elapsed time, log tail)
  - data card (rows per split, base rate, new-spike counts, measured lag)
  - live learning curves for the current trial (train and validation log-loss;
    validation AP per boosting round, with horizontal reference lines for the rule
    and logistic-regression validation AP, and a best-iteration marker)
  - hyperparameter trials table (params, best round, validation AP, seconds;
    best row highlighted)
  - feature importance (gain) of the best trial so far
  - validation calibration curve (after calibration)
  - final test results with 95% CIs
- **Test-set discipline:** while training, the dashboard shows **train and
  validation metrics only**. Test metrics appear only once status is `done`, after
  the single scoring pass, so watching the dashboard can never become repeated
  peeking at the test set.
- **Replay:** `train.yml` uploads `progress.json` as a workflow artifact. Dropping
  it into `runs/<id>/` replays the finished run in the same page.

## 8. Testing

All tests are offline, using small fixture CSVs and synthetic series.

- `alps`: known synthetic seasonal series gives expected values; hindsight
  invariance; the observation-count rule.
- `labels`: band transitions on synthetic ALPS paths (normal→alert = 1,
  stress→stress = 0, already-alert = not scored).
- `features`: no feature uses rows newer than t − lag; neighbour radius respected.
- `fetch`: fixture CSV parses; missing/renamed columns raise.
- `score`: idempotent upsert; outcome resolution correct at the 3-month boundary.
- `model`: the shuffled-label model is about the base rate.
- End-to-end run on a small fixture panel.

## 9. Out of scope (v1)

Alert push notifications; inflation-adjusted prices; FEWS NET as a second source
(possible later cross-check); neural or graph models; forecasting ALPS values.

## 10. Outward-facing steps needing separate approval

Creating the public GitHub repo, the public HF dataset, and enabling Pages.
