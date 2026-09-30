# Food Price Spike Warning

Predicts which WFP-monitored food markets will move into a **new** price spike (WFP ALPS alert or crisis) within the next three months, and grades its own live predictions as outcomes arrive.

- **Live page:** GitHub Pages for this repo (updated weekly)
- **Prediction log:** public Hugging Face dataset (see `HF_DATASET_REPO`)
- **Design:** `docs/superpowers/specs/2026-09-29-food-price-spike-warning-design.md`
- **Results:** `models/eval_report.md`

## How it works

1. Fetch WFP market prices from HDX (`global-wfp-food-prices`).
2. Compute ALPS point in time: each month's price against a seasonal-trend fit on *earlier* months only.
3. Label new spikes: a market in normal/stress whose ALPS reaches alert/crisis within 3 months.
4. Train XGBoost on the market's own ALPS path, nearby markets (previous month), national stress share, currency moves and season. Compare with a rule baseline and logistic regression, using a time split (test = 2022 onward, scored once).

## Run locally

    C:/ProgramData/anaconda3/python.exe -m venv .venv      # any Python >= 3.11
    .venv/Scripts/python -m pip install -e ".[dev]"
    .venv/Scripts/python -m pytest -q
    .venv/Scripts/python -m spikewarn.model --live          # train; watch http://localhost:8765/

The live training dashboard shows learning curves, trials, feature importance and calibration as training runs. Test-set results appear only after training finishes.

## Data and license

Data: World Food Programme, via the Humanitarian Data Exchange (CC BY-IGO). This is an independent project, not a WFP product. Code: MIT.
