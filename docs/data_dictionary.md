# Data dictionary

All tables are UTF-8 CSV with a header row. Dates are ISO `YYYY-MM-DD`; timestamps are ISO 8601.

---

## 1. Simulated dataset (`data/aiot_sim_seed<seed>.csv`)

| Column | Unit / type | Description |
|---|---|---|
| `timestamp` | datetime | 14:00 local observation time |
| `date` | date | Calendar date (one row per plot-season-day) |
| `site_id` | string | `gazipur`, `bogura`, `jashore` |
| `plot_id` | string | Site-prefixed plot identifier, e.g. `gazipur_P01` |
| `season_id` | string | e.g. `capsicum_2024`, `tomato_2025` |
| `crop` | string | `capsicum` or `summer_tomato` |
| `day` | integer | 0-based day within the season |
| `days_after_planting` | integer | Same as `day` in the current DGP |
| `growth_stage` | string | `seedling`, `vegetative`, `flowering_fruiting`, `maturity` |
| `soil_moisture` | m³/m³ | Observed volumetric water content (bias + noise, may be missing) |
| `soil_temp_c` | °C | Observed soil temperature |
| `soil_ec_ds_m` | dS/m | Observed electrical conductivity |
| `soil_ph` | pH | Observed soil pH |
| `n_index`, `p_index`, `k_index` | 0–1 | Observed nutrient indices (independent noise) |
| `nutrient_index` | 0–1 | Observed minimum of N, P, K |
| `air_temp_c` | °C | Air temperature |
| `humidity_pct` | % | Relative humidity |
| `rain_mm` | mm/day | Realised rainfall |
| `et0_mm` | mm/day | Realised reference evapotranspiration |
| `et0_forecast_1d`, `et0_forecast_2d` | mm/day | Noisy ET0 forecasts for the next 1–2 days |
| `rain_forecast_1d`, `rain_forecast_2d` | mm | Noisy rainfall forecasts for the next 1–2 days |
| `et0_forecast_7d_mean` | mm/day | Mean ET0 forecast over the next seven days |
| `rain_forecast_7d_sum` | mm | Total rainfall forecast over the next seven days |
| `irrigation_mm` | mm | Applied irrigation on the decision day |
| `fertigation_n_frac`, `fertigation_p_frac`, `fertigation_k_frac` | 0–1 | Applied nutrient fractions |
| `theta_true` | m³/m³ | Latent true soil moisture (never a model input) |
| `nutrient_true` | 0–1 | Latent true nutrient index |
| `water_stress` | 0/1 | `theta_true ≤ wilting_point + 0.05` after the step |
| `nutrient_stress` | 0/1 | `nutrient_true < 0.35` after the step |
| `target_theta_1d` | m³/m³ | θ at the next observation |
| `target_nutrient_1d` | 0–1 | Nutrient index at the next observation |
| `future_theta_2d` | m³/m³ | θ two days ahead |
| `event_theta30_2d` | 0/1 | `future_theta_2d ≥ 0.30` |
| `future_nutrient_stress` | 0/1 | Nutrient stress one day ahead |
| `event_nutrient_stress_7d` | 0/1 | Any nutrient-stress day in the next seven days |
| `horizon_complete` | bool | True when at least seven days remain in the season |

The last seven days of each plot-season have missing targets by construction.

---

## 2. Feature table (`features/features.csv`)

The feature table contains all dataset columns plus the following groups. `FEATURE_COLUMNS` in
`src/aiot/features.py` lists the predictors actually used by the models.

| Group | Examples | Notes |
|---|---|---|
| Calendar | `doy_sin`, `doy_cos`, `month` | Cyclical encoding of day of year |
| Crop / stage | `crop_capsicum`, `crop_tomato`, `stage_ordinal`, `stage_*` | One-hot and ordinal stage |
| Lags | `<col>_lag1`, `_lag2`, `_lag3`, `_lag7` | Within plot-season, strictly past |
| Rolling | `<col>_roll<w>_mean`, `_std` for w ∈ {3,7,14} | Shifted by one day before rolling |
| Deltas | `moisture_delta1`, `moisture_delta3`, `nutrient_delta1`, `nutrient_delta7` | Current minus lag |
| Water balance | `water_balance_7d` | Forecast rain minus seven-day ET0 demand |
| Anomalies | `moisture_anomaly_7d`, `nutrient_anomaly_7d` | Current minus seven-day rolling mean |
| Management recency | `days_since_irrigation`, `days_since_fertigation` | Capped at 30 days |
| Missingness | `soil_moisture_missing`, `nutrient_index_missing` | Added by the preprocessor |

`data_quality.json` records row/plot/season counts, duplicate rows, missing rates, out-of-range
counts and a dataset fingerprint.

---

## 3. Model predictions (`model_selection/predictions.csv`)

| Column | Description |
|---|---|
| `date`, `site_id`, `plot_id`, `season_id`, `crop` | Identifiers |
| `model`, `fold` | Requested model family and fold number |
| `target_theta_1d`, `target_nutrient_1d` | Realised continuous targets |
| `event_theta30_2d`, `event_nutrient_stress_7d` | Realised binary targets |
| `pred_theta_1d`, `pred_nutrient_1d` | Predictive means |
| `sd_theta_1d`, `sd_nutrient_1d` | Predictive standard deviations |
| `q05_*`, `q50_*`, `q95_*` | Predictive quantiles |
| `prob_theta30_2d` | Probability that θ ≥ 0.30 two days ahead |
| `prob_nutrient_stress_7d` | Probability of nutrient stress within seven days |

`model_summary.csv` reports the mean and SD of each metric per model and target. `model_ranking.csv`
contains the composite rank. `diebold_mariano.csv` contains pairwise DM statistics and p-values.
`selected_model.json` records the selected family, fitted name, fold count and the fitted names of
all candidates.

---

## 4. Bandit outputs

### `bandit/bandit_steps.csv`

| Column | Description |
|---|---|
| `episode_id`, `site_id`, `plot_id`, `season_id`, `crop` | Episode identifiers |
| `date`, `day` | Decision date and season day |
| `theta_obs`, `theta_true`, `nutrient_true` | Observed and latent states after the step |
| `p_theta30`, `p_nutrient_stress` | Risk signal used by the policy |
| `proposed_arm`, `arm` | Arm proposed by the policy and arm after the shield |
| `water_mm`, `nutrient_frac` | Executed action |
| `shield_flags` | Pipe-separated reason codes, empty when no intervention |
| `reward`, `oracle_reward`, `regret` | Realised reward and one-step oracle diagnostics |
| `water_stress`, `nutrient_stress` | Post-step stress indicators |
| `split`, `policy` | `train`/`test` and policy name |

### `bandit/bandit_summary.csv`

Held-out means per policy: episodes, mean reward, SD and standard error, total water, total nutrient
fraction, stress days (total, water, nutrient), shield interventions, mean regret and rank.

### Other bandit files

- `bandit_paired_tests.csv` — paired differences vs `rule_based` with bootstrap CI, Wilcoxon p-value
  and Cohen's dz.
- `bandit_learning_curve.csv` — mean reward per 10-day block on the training plots.
- `policies/<name>.json` — serialised learned parameters (LinUCB/Thompson/ε-greedy).
- `ope_logged_data.csv` — logged contexts, actions, propensities and rewards.
- `ope_estimates.csv` — IPS, SNIPS, DR, target-match rate, mean propensity, effective sample size and
  the on-policy mean reward of the evaluation split.

---

## 5. Controller outputs

### `controller/controller_steps.csv`

| Column | Description |
|---|---|
| `episode_id`, `day`, `date` | Identifiers |
| `water_mm`, `nutrient_frac`, `valve_minutes` | Actuator commands |
| `reward`, `theta_true`, `nutrient_true` | Simulated outcome |
| `water_stress`, `nutrient_stress` | Post-step stress |
| `p_theta30_2d`, `p_nutrient_stress_7d` | Forecast probabilities |
| `shield_flags` | Safety interventions |
| `days_since_irrigation` | Recency covariate |
| `policy` | `linucb` or `rule_based` |

### `controller/decisions_<policy>.csv`

One row per decision with the full `ControlDecision` record: timestamp, plot, site, crop, day,
proposed and executed arm, water, nutrient fraction, valve minutes, stock solution, forecast
probabilities, predicted states, current states, shield flags, mode and a human-readable
explanation.

---

## 6. Figures and tables

| File | Content |
|---|---|
| `fig01_descriptives.png` | Distributions of soil moisture, nutrient index, temperature, rain, ET0 |
| `fig02_model_comparison.png` | CRPS and Brier score by model family |
| `fig03_calibration.png` | Reliability diagrams for both event forecasts |
| `fig04_bandit_learning.png` | Training reward by 10-day block |
| `fig05_policy_tradeoff.png` | Water use vs reward, bubble size = stress days |
| `fig06_controller_series.png` | Soil moisture, irrigation and risk probabilities for one season |
| `tables/table_model_metrics.tex` | Rolling-origin metrics |
| `tables/table_model_ranking.tex` | Composite ranking |
| `tables/table_bandit_policies.tex` | Held-out policy comparison |
| `tables/table_descriptives.tex` | Descriptive statistics |
| `tables/table_controller.csv` | Controller comparison against the rule-based baseline |
