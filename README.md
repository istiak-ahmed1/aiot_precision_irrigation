# AIoT Precision Irrigation and Fertigation for Smallholder Capsicum and Summer Tomato

A reproducible research and engineering stack that forecasts soil-moisture and crop-nutrient
status, compares statistical, functional, machine-learning and deep-learning forecasters, and
closes the loop with a safety-shielded contextual bandit that schedules drip irrigation and
fertigation.

The package was developed for the PARTNER (World Bank/IFAD) DLI-3 project on AIoT-enabled
precision agriculture for smallholder vegetable production in Bangladesh (BARI capsicum and
summer-tomato varieties). It runs entirely offline on a laptop, a gateway or a Raspberry-Pi-class
edge node.

---

## 1. What the system does

| Layer | Function | Implementation |
|---|---|---|
| Data generation | Daily soil-water, nutrient, weather and sensor process for three sites and six seasons | `aiot.simulation` |
| Forecasting | Tomorrow's soil moisture and nutrient index with predictive quantiles; probability that moisture falls below 30 % in two days; probability of nutrient stress within seven days | `aiot.models`, `aiot.evaluation` |
| Model comparison | Persistence, linear ARX, FPCA-based functional regression, histogram gradient boosting, LSTM/MLP, ensemble | `aiot.models` |
| Decision | 12 joint water × nutrient actions chosen by LinUCB, Thompson sampling or ε-greedy, with a hard agronomic safety shield | `aiot.bandit` |
| Control | Millimetre-to-valve-minute translation, stock-solution dosing, MQTT payloads, audit ledger, forecast-model-in-the-loop | `aiot.controller` |
| Reporting | 300-dpi figures and booktabs LaTeX tables | `aiot.reporting` |

### Forecast targets

1. `target_theta_1d` — soil volumetric water content at 14:00 tomorrow.
2. `target_nutrient_1d` — nutrient index (min of N, P, K) tomorrow.
3. `event_theta30_2d` — indicator that θ ≥ 0.30 two days ahead.
4. `event_nutrient_stress_7d` — indicator that at least one nutrient-stress day (index < 0.35)
   occurs in the **next** seven days.

### Decision actions

Water ∈ {0, 4, 8, 12} mm × nutrient fraction ∈ {0, 0.5, 1.0} = 12 arms. The nutrient fraction is
applied jointly to N, P and K stock solutions.

### Reward

```
r_t = 1.0 · adequacy
    + 0.3 · max(0, (8 − water_mm)/8)
    + 0.2 · (1 − nutrient_frac)
    − 0.2 · (0.15 · water_mm/12 + 0.10 · nutrient_frac)
    − 0.8 · 1[water stress or nutrient stress]
```

`adequacy = 1 − 0.5·(water_stress + nutrient_stress)`. No yield number is invented anywhere in the
pipeline; the reward is an explicitly defined stress/adequacy proxy.

---

## 2. Installation

Python 3.11+ is required. From the project root:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

PyTorch is optional. When it is absent, the deep-learning family automatically uses a scikit-learn
multi-layer perceptron with the same interface and is recorded as `dl_mlp_fallback` in every result
table, so the substitution is never hidden.

---

## 3. Quick start

```bash
# Full pipeline: simulate → features → model selection → final model → bandit → controller → report
python -m aiot all --output runs/main

# Fast functional check (≈1 minute)
python -m aiot all --quick --output runs/quick

# Individual stages
python -m aiot simulate --output runs/main
python -m aiot features --output runs/main
python -m aiot select   --output runs/main --models persistence,stats_arx,fda,ml_hgb,dl_lstm,ensemble
python -m aiot finalise --output runs/main
python -m aiot bandit   --output runs/main --plots 2
python -m aiot control  --output runs/main
python -m aiot report   --output runs/main
```

On Windows PowerShell, set `PYTHONPATH=src` or install the package in editable mode:

```powershell
$env:PYTHONPATH = "src"
python -m aiot all --output runs/main
```

### Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers causal feature construction, target leakage, forward-looking event labels,
physical ranges, hydraulic conversions, safety-shield rules, every model's output contract and
the metric implementations.

---

## 4. Repository layout

```
config/simulation.yaml        sites, seasons, weather, sensor noise, management, model list
src/aiot/
  simulation.py               stochastic soil-water/nutrient DGP and target construction
  features.py                 leak-free lags, rolling statistics, calendar and management features
  models/
    base.py                   common fit/predict contract and probabilistic utilities
    statistical.py            persistence and linear ARX with residual-bootstrap intervals
    fda.py                    B-spline basis → FPCA scores → ARX
    ml.py                     histogram gradient boosting, quantile and calibrated classifiers
    dl.py                     optional PyTorch LSTM with scikit-learn MLP fallback
    ensemble.py               equal-weight ensemble
  evaluation.py               rolling-origin CV, CRPS, Brier, pinball, coverage, ECE, DM tests
  bandit.py                   LinUCB, Thompson, ε-greedy, baselines, shield, oracle, IPS/SNIPS/DR
  controller.py               forecast service, hydraulic translation, MQTT payload, audit ledger
  reporting.py                figures and LaTeX tables
  pipeline.py                 stage orchestration
  io.py                       loading, validation and provenance helpers
  cli.py                      command-line interface
tests/                        unittest suite
docs/                         methodology, data dictionary, deployment, journal outline
scripts/                      one-off development and smoke-test scripts
```

---

## 5. Outputs of a run

```
runs/main/
  data/                       simulated CSV + manifest with event rates and seed
  features/                   feature table and data-quality report
  model_selection/            fold_metrics.csv, model_summary.csv, model_ranking.csv,
                              predictions.csv, diebold_mariano.csv, selected_model.json
  final_model/                forecast_bundle.pkl and final_model.json
  bandit/                     bandit_steps.csv, bandit_episodes.csv, bandit_summary.csv,
                              bandit_paired_tests.csv, bandit_learning_curve.csv,
                              policies/*.json, ope_estimates.csv
  controller/                 controller_steps.csv, controller_summary.csv, decision ledgers
  figures/                    fig01 … fig06, 300 dpi
  tables/                     CSV and booktabs .tex versions of every table
  manifest.json               versions, runtime and selected model
```

---

## 6. Experimental protocol in one paragraph

The simulator generates daily observations at 14:00 for three sites, three plots per site and six
plot-seasons (capsicum and summer tomato, 2023–2026). Sensors include bias, Gaussian noise and 2 %
missing values; weather forecasts are deliberately imperfect. Forecast models are compared with
expanding-window rolling-origin validation, a seven-day gap between training and test, and four
30-day validation blocks. The composite rank averages ranks over CRPS, RMSE, MAE, pinball loss,
90 % interval coverage, Brier score, log loss, expected calibration error and AUC across the four
targets. Diebold–Mariano tests with a seven-day HAC window assess pairwise differences. The
selected model is refitted on all data and used by the controller. Bandit policies are trained on
two plots per site-season and evaluated, frozen, on a held-out third plot; comparisons use paired
bootstrap confidence intervals and Wilcoxon signed-rank tests. Off-policy estimates (IPS, SNIPS,
cross-fitted doubly robust) are reported with effective sample size as a diagnostic, not as a
substitute for the held-out evaluation.

Full details, equations and reporting guidance are in [docs/methodology.md](docs/methodology.md).

---

## 7. Edge deployment

The controller is deliberately dependency-light: NumPy, pandas and scikit-learn only. A gateway
runs `ForecastService.predict_latest()` once per day, passes the risk probabilities and sensor row
to `IrrigationController.decide()`, and publishes the returned MQTT payload to the valve and
fertigation topics. The safety shield runs locally and cannot be bypassed by the learned policy.
See [docs/deployment.md](docs/deployment.md) for wiring, calibration, fail-safe behaviour and a
bill of materials.

---

## 8. Scientific integrity notes

- Every reported number is produced by a script in this repository; no result is hard-coded.
- Targets are constructed only from future states inside the same plot-season, and the last seven
  days of each season are masked from supervised fitting.
- Feature construction never uses target, future-state or stress columns. A unit test enforces
  this invariant.
- `dl_lstm` may be reported as `dl_mlp_fallback`; the fitted name is stored next to every metric.
- The simulation is a purpose-built experimental testbed, not a validated crop-growth model.
  Field calibration is required before any agronomic or yield claim.

---

## 9. License and citation

Code is released for research use within the PARTNER project. Cite the accompanying manuscript
and this repository. A `CITATION.cff` template is included.
