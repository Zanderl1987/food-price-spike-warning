# Food Price Spike Early Warning — Design

**Date:** 2026-09-29
**Status:** Approved in conversation; awaiting written-spec review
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
  residuals. The exact regression form (level vs log price, trend terms, month
  dummies) follows the WFP technical note. Pinning it, with the citation, in the
  module docstring is the first implementation task.
- ALPS at t is computed only if at least 30 of the prior 36 months are observed;
  otherwise it is missing.
- **Hindsight invariance is a hard requirement:** appending future months to a
  series must leave every earlier ALPS value bit-for-bit unchanged (tested).

## 4. Features (`features.py`)

All features for month t use only rows available by t minus the publication lag.
The lag is measured at build time as how far HDX's latest month trails today,
rounded up to whole months, and applied uniformly. Historical publication dates
are not recoverable.

| Group | Features |
|---|---|
| Own history | ALPS at t; ALPS change over 1, 2, 3 months; log price change over 1, 3, 6 months; months since last alert |
| Neighbours | mean and max ALPS of the same commodity in other markets within 250 km (haversine on lat/lon); share of the country's series in stress-or-worse at t |
| Currency | country-month median of `price / usdprice` → its 1- and 3-month log change |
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
- **Uncertainty:** block bootstrap over country-months (1,000 resamples) for 95% CIs,
  because markets within a country spike together.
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
