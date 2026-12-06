# Journal article outline

Target outlets: *Computers and Electronics in Agriculture*, *Smart Agricultural Technology*,
*Agricultural Water Management*, or *Frontiers in Sustainable Food Systems*. The contribution is a
reproducible, simulation-first evaluation of forecast-model choice and contextual-bandit control for
smallholder drip irrigation and fertigation.

---

## Working title

**Forecast model choice or control policy? A reproducible comparison of statistical, functional,
machine-learning and deep-learning forecasts for AIoT drip irrigation of capsicum and summer
tomato**

Alternative: *From 14:00 sensing to tomorrow's valve: a safety-shielded contextual bandit for
precision irrigation and fertigation of smallholder vegetables.*

---

## Abstract skeleton (250 words)

1. Problem: smallholder vegetable growers over- and under-irrigate because they lack a daily,
   probabilistic decision rule that jointly manages water and nutrients.
2. Gap: forecasting studies rarely test whether a better forecast improves the control decision, and
   bandit studies rarely use a realistic, calibrated sensor/weather process.
3. Approach: a daily soil-water/nutrient simulator for three Bangladeshi sites and six capsicum and
   summer-tomato seasons; rolling-origin comparison of persistence, ARX, FPCA, gradient boosting,
   LSTM/MLP and an ensemble on four targets; a 12-arm contextual bandit with a hard safety shield.
4. Results: [selected model] achieved the best composite rank (CRPS [x], Brier [y]); the LinUCB
   controller reduced irrigation by [z] % relative to farmer practice at equal or lower stress.
5. Contribution: an end-to-end, open, reproducible pipeline and an honest account of what the
   simulation can and cannot claim.

---

## 1. Introduction

- Precision irrigation and fertigation for smallholders; the cost of a wrong daily decision.
- Why a probabilistic forecast is needed: decisions are made before the state is known.
- Why forecast quality alone is insufficient: the action space is discrete, constraints are hard,
  and the reward is asymmetric (stress penalties).
- Contributions:
  1. a calibrated daily DGP with imperfect forecasts and sensor noise;
  2. a four-family forecast comparison on four targets with proper scoring rules;
  3. a safety-shielded contextual bandit trained on some plots and evaluated on held-out plots;
  4. a controller that translates millimetres into valve minutes and stock volumes;
  5. a fully reproducible codebase with tests and an experiment manifest.

## 2. Related work

- Soil-moisture forecasting: ARIMA/ARX, recurrent networks, gradient boosting, hybrid models.
- Functional data analysis in agriculture: growth curves, spectral data, weather trajectories.
- Contextual bandits and reinforcement learning in irrigation: mostly simulation-only, rarely with
  a hard safety layer or a forecast model in the loop.
- Gap statement: no study jointly compares forecast families and control policies on the same
  calibrated process with a held-out-plot protocol.

## 3. Data-generating process

- Sites, seasons, crops, varieties (BARI capsicum and summer tomato).
- Weather model, water balance, nutrient pools, stress definitions, sensor model, behaviour policy.
- Target definitions and the forward seven-day event (explicitly distinguish from a backward
  rolling window).
- Calibration targets: 22–28 % θ ≥ 30 % events, 20–30 % seven-day nutrient-stress events.

## 4. Forecasting models

- Persistence; ARX with residual bootstrap; FPCA-FDA; HistGradientBoosting; LSTM (MLP fallback);
  equal-weight ensemble.
- Hyperparameters and the fallback disclosure rule.

## 5. Validation and metrics

- Expanding-window rolling origin, 7-day gap, 30-day blocks, 4 folds.
- CRPS, RMSE, MAE, pinball, coverage, Brier, log loss, ECE, AUC.
- Composite rank, Diebold–Mariano with HAC(7), bootstrap intervals.

## 6. Contextual bandit and controller

- Context vector, 12 arms, reward, training/test plot split.
- LinUCB, Thompson, ε-greedy, random, calendar, rule-based.
- Safety shield rules and audit reason codes.
- One-step oracle and regret; hydraulic translation; MQTT contract.

## 7. Results

Suggested table/figure mapping:

| Item | Source |
|---|---|
| Table 1 | Descriptive statistics (`table_descriptives.tex`) |
| Table 2 | Forecast metrics by model and target (`table_model_metrics.tex`) |
| Table 3 | Composite ranking (`table_model_ranking.tex`) |
| Table 4 | Held-out bandit comparison (`table_bandit_policies.tex`) |
| Table 5 | Paired tests vs farmer practice (`table_bandit_paired.csv`) |
| Figure 1 | Sensor and weather distributions (`fig01`) |
| Figure 2 | CRPS and Brier by model (`fig02`) |
| Figure 3 | Reliability diagrams (`fig03`) |
| Figure 4 | Bandit learning curves (`fig04`) |
| Figure 5 | Water–reward–stress trade-off (`fig05`) |
| Figure 6 | Controller time series (`fig06`) |

Report:

- which family wins on each target and whether the ranking is stable across folds;
- calibration quality of the two event forecasts;
- reward, water use and stress days for each policy with paired confidence intervals;
- the shield intervention rate and its effect (ablation with and without the shield);
- OPE estimates with effective sample size, explicitly labelled as a robustness check.

## 8. Discussion

- Forecast quality vs control performance: does the best CRPS model produce the best policy?
- Why a safety shield changes the learning problem (constrained action set, rescue actions).
- Water savings vs stress risk; the cost of conservative thresholds.
- Transferability: site-specific field capacity and variety parameters.
- Limitations from `docs/methodology.md` §9.

## 9. Conclusion

- Three to five quantitative claims, each tied to a table or figure.
- No yield claim; the output is a decision-support method, not an agronomic yield trial.
- Next step: shadow-mode field validation at the three sites.

---

## Reporting checklist

- [ ] Every number in the abstract appears in a table or figure.
- [ ] Model fallback (`dl_mlp_fallback`) is disclosed wherever DL results appear.
- [ ] The simulator is described as a testbed, not a validated crop model.
- [ ] The one-step oracle is labelled as a lower bound, not the dynamic optimum.
- [ ] OPE is labelled as a robustness check with ESS reported.
- [ ] Confidence intervals and test statistics accompany every comparative claim.
- [ ] Code and configuration are available; the manifest records versions and runtime.
- [ ] No fabricated yield, profit or adoption figures.
