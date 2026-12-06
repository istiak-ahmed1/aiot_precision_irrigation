# Methodology

This document describes the data-generating process, the forecasting models, the validation
protocol, the contextual-bandit formulation and the statistical tests implemented in the code. It
is written so that a referee can reproduce every number from the configuration file and the
commands in the README.

---

## 1. Scope and unit of analysis

The unit is one **plot-season-day**: a single plot at 14:00 local time on one day of a capsicum or
summer-tomato season. Three sites represent distinct soil types (Gazipur, Bogura, Jashore), with
field capacities 0.30, 0.28 and 0.32 m³/m³ and wilting points 0.14, 0.12 and 0.15. Each site has
three plots and six seasons, alternating capsicum (150 days, October planting) and summer tomato
(140 days, February planting) from 2023 to 2026.

A daily rather than hourly step is used because the decision cadence of the deployed controller is
one irrigation decision per day and because the forecast horizons of interest are 1, 2 and 7 days.
The 14:00 timestamp matches the afternoon sensor reading used by the field gateway.

---

## 2. Data-generating process

### 2.1 Weather

Potential evapotranspiration follows a seasonal sinusoid plus AR(1) noise:

```
ET0_t = clip(4.2 + 1.2·sin(2π(doy−100)/365) + η_t, 1.0, 9.5)
η_t = 0.55·η_{t−1} + ε_t,  ε_t ~ N(0, 0.55²)
```

Rainfall is a two-state Markov process whose wet probability rises from 0.10 in the dry season to
0.42 during the monsoon (day 150–300), with gamma-distributed wet-day amounts (shape 1.4, mean
9 mm, clipped at 120 mm). Temperature and humidity follow seasonal and diurnal terms with noise.

Forecasts are intentionally imperfect. The one-day ET0 forecast is the realised value multiplied by
log-normal noise with σ = 0.18; the one-day rain forecast is perturbed by log-normal noise with
σ = 0.45 when rain occurs. Two-day and seven-day forecasts aggregate the corresponding future
window and add independent noise. Forecast error is therefore part of the learning problem, not an
assumption of perfect foresight.

### 2.2 Soil-water balance

All water terms are millimetres over the root zone. With root depth `Z_r` (0.35 m capsicum, 0.40 m
tomato), the update is

```
I_t   = min(rain_t + water_mm_t, 80)
R_t   = 0.25·max(0, rain_t − 40)
K_s,t = clip((θ_t − θ_wp)/(θ_fc − θ_wp), 0, 1)
ET_a,t = ET0_t · K_c(stage_t) · K_s,t
θ*    = θ_t + (I_t − R_t − ET_a,t)/(1000·Z_r)
D_t   = 0.80·1000·Z_r·max(0, θ* − θ_fc)
θ_{t+1} = clip(θ* − D_t/(1000·Z_r), 0.85·θ_wp, θ_sat)
```

`K_c` follows the standard initial/mid/late curve (capsicum 0.60/1.05/0.90; tomato 0.70/1.15/0.85)
with linear transitions at 20 %, 50 % and 85 % of season length. Deep drainage is 80 % of the
excess above field capacity within one day. The lower clip at 0.85·θ_wp is a numerical floor, not
an agronomic claim.

### 2.3 Nutrient pools

Nitrogen, phosphorus and potassium are tracked separately as indices in [0, 1]:

```
demand_t = crop_demand · (0.35 + 0.85·sin(π·min(1.15·progress_t, 1)))
uptake_t = 0.0395·demand_t·(0.45 + 0.55·K_s,t)
leach_t  = 0.0018·max(0, D_t − 2)

N_{t+1} = clip(N_t + 0.0018 − uptake_t·N_t − leach_t·N_t + 0.028·n_frac_t, 0, 1)
P_{t+1} = clip(P_t + 0.0010 − 0.0115·demand_t·P_t − 0.6·leach_t·P_t + 0.020·p_frac_t, 0, 1)
K_{t+1} = clip(K_t + 0.0014 − 0.0145·demand_t·K_t − 0.8·leach_t·K_t + 0.024·k_frac_t, 0, 1)
nutrient_index_t = min(N_t, P_t, K_t)
```

The minimum reflects Liebig's law: the most limiting nutrient governs the stress indicator. The
coefficients were calibrated so that the stochastic farmer-practice policy produces roughly 15–25 %
nutrient-stress days and 20–30 % seven-day stress events, which yields a non-degenerate binary
forecasting problem. This calibration is an experimental design choice and is reported as such.

### 2.4 Stress definitions

```
water_stress_t    = 1[θ_{t+1} ≤ θ_wp + 0.05]
nutrient_stress_t = 1[nutrient_index_{t+1} < 0.35]
```

The moisture-stress threshold is deliberately conservative (near the wilting point); the 30 %
target used in the forecasting task is a management band around field capacity, not a stress
threshold. This distinction is stated explicitly to avoid conflating "below the 30 % management
band" with "physiologically stressed".

### 2.5 Sensors

Observed values are the true state plus a plot-specific bias and Gaussian noise:

| Variable | Bias SD | Noise SD |
|---|---|---|
| Soil moisture | 0.006 | 0.009 |
| Nutrient index | 0.025 | 0.035 |
| EC | — | 0.08 dS/m |
| pH | — | 0.08 |

Each soil and nutrient variable is independently missing with probability 0.02, which creates the
missingness indicators used by the preprocessor. The observation model is applied at every daily
step, including the state used by the behaviour policy, so the policy sees noisy data.

### 2.6 Behaviour policy and logged data

The default management policy is a noisy threshold rule: water 12 mm below θ = 0.20, 8 mm below
0.25, a random choice of 0/4/8 mm below 0.29 and zero otherwise; nutrient fraction 1.0 below 0.30,
0.5 below 0.45 and zero otherwise. With probability 0.22 the water and nutrient choices are replaced
by independent uniform draws from the action grid. This creates overlap for off-policy evaluation
while remaining agronomically plausible.

### 2.7 Targets

For each plot-season, sorted by date:

```
target_theta_1d        = θ_{t+1}
target_nutrient_1d     = nutrient_index_{t+1}
future_theta_2d        = θ_{t+2}
event_theta30_2d       = 1[θ_{t+2} ≥ 0.30]
event_nutrient_stress_7d = max_{k=1..7} nutrient_stress_{t+k}
horizon_complete       = (last_date − date) ≥ 7 days
```

All four targets are set to missing when `horizon_complete` is false. No target uses past
information, and the seven-day event is explicitly forward-looking; this is enforced by a unit
test.

---

## 3. Feature construction

Features are computed only from information available at 14:00 on day *t*:

- raw sensor and weather columns (soil moisture, temperature, EC, pH, N/P/K indices, nutrient
  index, air temperature, humidity, rain, ET0, one/two/seven-day forecasts, irrigation and
  fertigation fractions, days after planting);
- calendar terms (sine/cosine of day of year, month), crop one-hots and growth-stage indicators;
- lags 1, 2, 3 and 7 of soil moisture, nutrient index, soil temperature, ET0, rain, irrigation and
  nitrogen fraction;
- shift-1 rolling means and standard deviations over 3, 7 and 14 days;
- first differences, seven-day water balance (`rain_forecast_7d_sum − 7·et0_forecast_7d_mean`),
  anomalies against the seven-day rolling mean, and days since irrigation/fertigation.

Every lag and rolling statistic is computed within `(plot_id, season_id)` and shifted so that the
current row never enters its own predictor. The global `FEATURE_COLUMNS` list is the single source
of truth for model inputs, and a unit test asserts that no target, future-state or stress column
appears in it.

Preprocessing is fitted on the training fold only: median imputation, 0.1 %/99.9 % clipping to
control extrapolation, and two missingness indicators for soil moisture and nutrient index.

---

## 4. Forecasting models

### 4.1 Persistence

Tomorrow's moisture equals today's observation; tomorrow's nutrient equals today's observation.
Predictive uncertainty is the empirical distribution of one-step changes in the training data.
Event probabilities are obtained by Monte Carlo over that distribution.

### 4.2 Linear ARX (statistical)

Ridge regression with standardised predictors for the two continuous targets. Quantiles come from
a residual bootstrap (500 draws). Two logistic regressions with the same predictors estimate the
two event probabilities, and their outputs are calibrated with isotonic regression on the training
fold. This is the interpretable statistical benchmark.

### 4.3 Functional data analysis (FDA)

For each of soil moisture, nutrient index, ET0 and soil temperature, the last 14 days are projected
onto a six-dimensional cubic B-spline basis. The resulting 24 coefficients are reduced to six
functional principal components by PCA. The scores are appended to the scalar feature set and fed
to the same ARX/logistic backbone. This tests whether a functional representation of the recent
trajectory adds information beyond scalar lags.

### 4.4 Histogram gradient boosting (ML)

`HistGradientBoostingRegressor` with quantile losses (0.05, 0.50, 0.95) for the continuous targets
and `HistGradientBoostingClassifier` with isotonic calibration for the events. Categorical
handling is native, and missing values are handled by the tree splits rather than imputed.

### 4.5 Deep learning (DL)

An LSTM over the 14-day sequence of features (one hidden layer, 48 units, dropout 0.1, early
stopping on a chronological 15 % validation split) with four output heads: moisture mean, nutrient
mean, and two event logits. Gaussian heads provide quantiles; event heads are calibrated on the
validation split. When PyTorch is unavailable, a scikit-learn MLP with the same four heads is used
and reported as `dl_mlp_fallback`.

### 4.6 Ensemble

Equal-weight average of the ARX, FDA and ML predictions, with probability averaging for events.
No stacking is used, so the ensemble cannot leak validation information.

---

## 5. Validation protocol

Expanding-window rolling-origin validation with a seven-day gap:

- the data are ordered by date;
- each fold trains on all rows up to a cutoff and tests on the next 30 calendar days;
- a seven-day gap between the last training date and the first test date prevents leakage from
  overlapping forecast horizons;
- four folds are used, subject to a minimum of 60 training dates and 100 training rows; otherwise
  a 70/30 chronological split is used and the fallback is recorded.

Sequence models receive a 14-day warm-up context before each test block; predictions are made on
the context and then filtered to the test indices, so no future information enters the recurrent
state.

### Metrics

| Target type | Metrics |
|---|---|
| Continuous | CRPS (Gaussian), RMSE, MAE, pinball loss at 0.05/0.50/0.95, 90 % interval coverage |
| Binary | Brier score, log loss, expected calibration error (10 bins), AUC |

The composite rank averages the within-target ranks of CRPS, RMSE, MAE, median pinball loss,
absolute coverage error, Brier, log loss, ECE and negative AUC. Lower composite rank is better.

### Pairwise tests

Diebold–Mariano statistics use squared error for continuous targets and Brier loss for binary
targets, with a HAC/Newey–West correction of order 7 to account for the seven-day overlap induced
by the multi-day targets. At least 30 common observations are required.

---

## 6. Contextual bandit

### 6.1 Formulation

At each day the controller observes a 16-dimensional context

```
x = [1, θ̃, deficit, ñ, nutrient_deficit, season_progress, stage/3,
     rain1/10, ET0_1/6, (rain7/50 − ET0_7/8),
     2(p_θ−0.5), 2(p_n−0.5), 2(p_θ−0.5)·deficit,
     1[tomato], days_since_irrigation/14, weekly_water/70]
```

where `θ̃` and `ñ` are scaled sensor readings, `deficit = (θ_fc − θ)/(θ_fc − θ_wp)`, and
`p_θ, p_n` are the forecast-model probabilities. The action set is the 12-point water × nutrient
grid. The reward is defined in Section 1 of the README.

The environment is the same `PlotSimulator` used for data generation, reset per plot-season, so
the bandit faces the same sensor noise, weather and nutrient dynamics as the forecasting models.

### 6.2 Policies

- **LinUCB (disjoint):** per-arm ridge regression with `A_a = I + Σ x xᵀ`, `b_a = Σ r x`,
  index `θ_aᵀx + α√(xᵀA_a⁻¹x)`, updated by Sherman–Morrison. `α = 0.35`.
- **Thompson sampling:** Bayesian linear regression per arm with noise variance 0.15; actions are
  sampled from the posterior.
- **ε-greedy:** sample-average estimates with ε = 0.10.
- **Random:** uniform over the 12 arms (lower bound).
- **Calendar:** 8 mm every third day and 0.5 nutrient every tenth day (traditional schedule).
- **Rule-based:** the deterministic part of the farmer-practice thresholds (no learning).

### 6.3 Training and evaluation split

Learning policies are trained sequentially on two plots per site-season (36 plot-seasons in the
full run) and then frozen for a held-out third plot (18 plot-seasons). Baselines are evaluated on
the same held-out plots. This mirrors deployment: tune on past seasons and plots, then switch the
controller on. Episodes are paired by plot-season, so policy differences are computed on identical
weather and initial conditions.

### 6.4 Safety shield

The shield is applied after the policy and before the actuator:

1. skip water if θ ≥ θ_fc − 0.02;
2. skip water if the one-day rain forecast ≥ 8 mm;
3. apply at least 8 mm if θ ≤ θ_wp + 0.06 or if `p_θ ≥ 0.80` and θ is below the field-capacity
   buffer;
4. skip nutrient if the index ≥ 0.80; apply at least 0.5 if the index ≤ 0.32 or
   `p_n ≥ 0.80` and the index < 0.60;
5. cap weekly water at 70 mm and weekly nutrient at 5.0 fraction units;
6. add 2 mm of carrier water when fertigation is requested without irrigation; otherwise defer
   fertigation.

Every intervention is logged with a reason code, so the shield's effect is auditable and can be
ablated.

### 6.5 Oracle and regret

Because the simulator exposes a pure transition function, the exact one-step best action can be
computed by enumerating the 12 arms on a copy-free preview. Regret is the difference between the
oracle's immediate reward and the realised reward. This is a **one-step** oracle, not the full
dynamic optimum; it is reported as a diagnostic lower bound on attainable regret.

### 6.6 Off-policy evaluation

A separate logged dataset is generated with 35 % uniform exploration. The target LinUCB policy is
fitted on 70 % of the log and evaluated on the remaining 30 % using IPS, SNIPS and a cross-fitted
doubly robust estimator with a ridge reward model. Effective sample size is reported alongside the
estimates. Because overlap is limited by the threshold behaviour policy, these estimates are
presented as a robustness check, not as the primary evidence; the held-out on-policy comparison is
the primary result.

---

## 7. Controller

`ForecastService` keeps a rolling raw-data buffer, rebuilds features with the same lag/window
configuration used in training, applies the saved preprocessor and calls the selected model. The
controller then:

1. obtains `(p_θ, p_n)`;
2. builds the context and asks the policy for an arm;
3. applies the shield;
4. converts millimetres to valve minutes:

```
litres = water_mm · area_m²
effective_flow = drip_flow_lph_per_m² · area_m² · efficiency
minutes = clip(litres / effective_flow · 60, 0, max_valve_minutes)
```

5. computes stock solution volume at 12 mL/m² per unit nutrient fraction;
6. writes a decision to the audit ledger and emits an MQTT-ready payload.

Defaults are 100 m² per plot, 2.2 L h⁻¹ m⁻² emitter discharge, 90 % application efficiency and a
90-minute maximum valve runtime. These are configuration values, not measurements; they must be
replaced with field calibration before deployment.

---

## 8. Statistical reporting

- Forecast comparisons: mean ± SD over folds, composite rank, pairwise Diebold–Mariano p-values.
- Bandit comparisons: paired mean differences, percentile bootstrap 95 % confidence intervals
  (2,000 resamples), Wilcoxon signed-rank p-values and Cohen's dz.
- Calibration: reliability diagrams with at least 20 observations per bin.
- All figures are generated at 300 dpi with a colour-blind-safe palette; all tables are exported as
  CSV and booktabs LaTeX.

---

## 9. Limitations

1. The simulator is a deliberately explicit testbed, not a validated crop model. Absolute yield
   effects cannot be inferred.
2. Sensor bias and noise are stationary; real probes drift and require recalibration.
3. The nutrient model aggregates complex soil chemistry into three indices.
4. The bandit's one-step oracle is not the dynamic optimum.
5. Off-policy estimates have low effective sample size under a threshold logging policy.
6. The DL family may fall back to an MLP when PyTorch is unavailable; the fitted name is always
   reported.
7. Field validation with the BARI varieties at the three sites is required before any extension
   recommendation.

These limitations are part of the contribution: they define exactly what the simulation can and
cannot support.
