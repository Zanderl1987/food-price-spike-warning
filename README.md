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

    python -m venv .venv    # Python >= 3.11 (on Windows use the full path to python.exe if needed)
    .venv/Scripts/python -m pip install -e ".[dev]"
    .venv/Scripts/python -m pytest -q
    .venv/Scripts/python -m spikewarn.model --live          # train; watch http://localhost:8765/

The live training dashboard shows learning curves, trials, feature importance and calibration as training runs. Test-set results appear only after training finishes.

## Deploying

One-time setup in the GitHub repo:

- Actions **variable** `HF_DATASET_REPO`, for example `user/food-price-spike-warning`. This is a public Hugging Face dataset and it must exist before the first weekly run.
- Actions **secret** `HF_TOKEN`: a Hugging Face write token.
- Settings > Pages > Source = "GitHub Actions".
- Settings > Actions > General > "Allow GitHub Actions to create and approve pull requests" (needed by `train.yml`).

Commit a trained model in `models/` before the first scheduled weekly run. Without it the run fails before publishing anything.

Pull requests opened by `train.yml` use `GITHUB_TOKEN`, so they do not trigger other workflows.

The weekly command (reads `HF_TOKEN` from the environment):

    python -m spikewarn weekly --hf-repo <user/repo>

## Data and license

Data: World Food Programme, via the Humanitarian Data Exchange (CC BY-IGO). This is an independent project, not a WFP product. Code: MIT.
