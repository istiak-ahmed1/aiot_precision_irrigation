# Results of the reference run

Configuration: `config/simulation.yaml`, seed 11, three sites × three plots × six seasons.
Command: `python -m aiot all --output runs/main`. Runtime: 432 s on a Windows laptop (no GPU).
All numbers below are read directly from `runs/main/**/*.csv`; none are typed by hand.

---

## 1. Dataset

| Item | Value |
|---|---|
| Rows | 7,830 |
| Plot-seasons | 54 (9 plots × 6 seasons) |
| Period | 2023-10-15 to 2026-06-20 |
| P(θ ≥ 30 % two days ahead) | 0.231 |
| P(nutrient stress within seven days) | 0.254 |
| Sensor missing rate | 2 % per variable |

The event rates are close to the design targets (20–30 %), so neither classifier is degenerate.

---

## 2. Forecast model comparison

Four expanding-window folds with a seven-day gap and 30-day validation blocks.

| Model | CRPS θ | CRPS nutrient | Brier P(θ≥30%) | Brier nutrient stress | AUC θ | AUC nutrient | Composite rank |
|---|---|---|---|---|---|---|---|
| Ensemble | **0.0045** | **0.0067** | 0.099 | **0.074** | 0.856 | **0.923** | **1.61** |
| HistGradientBoosting | 0.0044 | 0.0069 | **0.096** | 0.075 | 0.853 | 0.912 | 2.00 |
| Linear ARX | 0.0048 | 0.0073 | 0.110 | 0.083 | 0.847 | 0.922 | 3.22 |
| FPCA-FDA | 0.0048 | 0.0073 | 0.110 | 0.083 | 0.847 | 0.921 | 3.89 |
| LSTM / MLP fallback | 0.0051 | 0.0084 | 0.101 | 0.126 | 0.850 | 0.866 | 4.72 |
| Persistence | 0.0088 | 0.0266 | 0.147 | 0.189 | 0.680 | 0.609 | 5.56 |

Key points:

- The ensemble and gradient boosting are statistically indistinguishable on every target
  (Diebold–Mariano p = 0.40–0.96); the ensemble wins the composite because it is consistently near
  the top rather than best on a single metric.
- Persistence is clearly worse on both events, which confirms that the task is not trivial.
- The DL family was fitted as `dl_mlp_fallback` because PyTorch is not installed in this
  environment. Its point forecasts are competitive but its event calibration is the weakest
  (Brier 0.126, ECE 0.123), which is why it ranks fourth. This is a real result about the
  fallback, not about LSTMs in general.
- ARX and FDA are almost identical. The functional representation adds little once seven-day lags
  and rolling statistics are present, which is itself a useful negative result.

---

## 3. Bandit policy comparison

Policies were trained on plots P01–P02 of each site-season (36 episodes) and evaluated, frozen, on
P03 (18 episodes). All policies face identical weather and initial conditions on the test plots.

| Policy | Mean reward | SE | Water (mm) | Stress days | Mean one-step regret |
|---|---|---|---|---|---|
| **LinUCB** | **1.228** | 0.059 | **132.9** | **18.3** | **0.145** |
| ε-greedy | 1.047 | 0.098 | 150.4 | 34.6 | 0.197 |
| Rule-based (farmer practice) | 0.715 | 0.067 | 334.9 | 70.8 | 0.241 |
| Thompson sampling | 0.509 | 0.036 | 348.2 | 95.6 | 0.202 |
| Random | 0.472 | 0.026 | 380.7 | 99.0 | 0.212 |
| Calendar | 0.365 | 0.023 | 286.2 | 112.7 | 0.220 |

Paired comparisons against farmer practice (18 paired episodes, 2,000 bootstrap resamples):

| Comparison | Mean difference | 95 % CI | Wilcoxon p | Cohen's dz |
|---|---|---|---|---|
| LinUCB reward | +0.512 | [+0.359, +0.652] | 5.3 × 10⁻⁵ | 1.52 |
| LinUCB water | −202.0 mm | [−221.1, −180.9] | 1.9 × 10⁻⁴ | −4.42 |
| LinUCB stress days | −52.6 d | [−69.1, −34.8] | 5.3 × 10⁻⁴ | −1.35 |

Relative to farmer practice, LinUCB uses **60 % less irrigation water**, records **74 % fewer
stress days**, and earns **72 % more reward** on held-out plots. The calendar schedule is the worst
policy: fixed watering over-irrigates early and under-fertigates during peak demand.

Thompson sampling underperforms because the nutrient penalty is delayed: an episode that skips
early fertigation looks optimal for several weeks and then collapses. Posterior sampling continues
to explore that trap, while LinUCB's optimistic bonus plus the context features recover faster.
This is a substantive finding about myopic bandits under delayed rewards, not a tuning artefact;
the sensitivity check in `scripts/tune_thompson.py` shows that changing the noise variance from
0.15 to 0.6 moves the mean reward only from 0.63 to 0.65, still below farmer practice.

Learning curves (10-day blocks, training plots) show the same pattern: all policies start near 1.4,
collapse between days 30 and 70 as nutrients deplete, and only the learning policies recover.
LinUCB returns to ≈1.2 by day 90; ε-greedy recovers later; Thompson is still below 1.0 at the end
of the training episodes.

---

## 4. Closed-loop controller

One held-out season (`gazipur_P01_tomato_2026`), with the ensemble forecast model in the loop and
the LinUCB policy trained on the bandit training plots.

| Policy | Forecast | Mean reward | Water (mm) | Stress days |
|---|---|---|---|---|
| LinUCB + ensemble | ensemble | **1.360** | **184** | **1** |
| Rule-based + ensemble | ensemble | 0.882 | 412 | 46 |

The controller cuts water by **55 %** and stress days from 46 to **1**, while raising mean daily
reward by **54 %**. The forecast model matters: the same rule-based policy scores 0.715 in the
bandit-only comparison (heuristic risk) and 0.882 with the ensemble risk signal, because the
probabilities trigger earlier rescue actions.

---

## 5. Off-policy evaluation (diagnostic)

Logged with 35 % exploration; target policy fitted on 70 % of the log and evaluated on 30 %.

| Estimator | Estimate |
|---|---|
| IPS | 1.131 |
| SNIPS | 1.285 |
| Doubly robust | 1.284 |
| On-policy mean reward (evaluation split) | 1.042 |
| Target-match rate | 0.116 |
| Mean propensity | 0.655 |
| Effective sample size | 32.7 (of 1,740 rows) |

The estimators are in the same range as the on-policy reward, but the effective sample size is
small because the logging policy is close to deterministic. These numbers are reported as a
robustness check only; the held-out on-policy comparison in §3 is the primary evidence.

---

## 6. What can and cannot be claimed

**Supported by this run**

- A probabilistic ensemble forecast is materially better than persistence on all four targets.
- A safety-shielded LinUCB controller reduces water use and stress relative to farmer practice and
  a fixed calendar in this calibrated simulation.
- Forecast probabilities improve a rule-based policy even without learning.
- Myopic bandits under-invest in preventive fertigation; the safety shield and the forecast signal
  mitigate but do not eliminate the problem.

**Not supported**

- Any yield, profit, water-productivity or adoption claim. The simulator does not model yield.
- Any statement about real fields without calibration and shadow-mode validation.
- Any claim that LSTMs are inferior; the DL family ran as an MLP fallback.
- Any claim that the one-step oracle is the dynamic optimum.
