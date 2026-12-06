# Field deployment guide

This guide describes how to take the simulator-trained controller to a real plot. It covers the
reference hardware, gateway software, sensor calibration, MQTT topics, fail-safe behaviour and the
commissioning checklist. Values marked **calibrate** must be measured on site; the defaults are
placeholders, not agronomic recommendations.

---

## 1. Reference architecture

```
 Soil probe ─┐
 NPK probe  ─┼─ RS-485 / SDI-12 ─→ Edge gateway ─→ MQTT broker ─→ Valve controller
 EC/pH      ─┤   (Modbus RTU)        (Python)          │            (solenoid + pump)
 Weather    ─┘                       │                 └─→ Dashboard / SMS alerts
                                     └─ local SQLite + decision ledger
```

The gateway performs four jobs once per day at 14:00:

1. read and validate the sensor frame;
2. append it to the rolling history buffer;
3. call `ForecastService.predict_latest()` and `IrrigationController.decide()`;
4. publish the actuator payload and archive the decision.

The learned policy never controls the valve directly: the safety shield and the hydraulic
translation sit between the policy and the actuator.

---

## 2. Bill of materials (per site)

| Item | Specification | Quantity | Notes |
|---|---|---|---|
| Soil moisture probe | Capacitive, 0–60 % VWC, ±3 % | 3 per plot | Calibrate against gravimetric samples |
| Soil temperature | Integrated or separate PT1000 | 1 per plot | Optional if probe includes it |
| EC/pH probe | ISE or combined, 0–4 dS/m, pH 3–10 | 1 per plot | Weekly two-point calibration |
| NPK probe | Ion-selective, Modbus RTU | 1 per plot | Highest drift; recalibrate monthly |
| Gateway | Raspberry Pi 4 (2 GB) or industrial x86 | 1 per site | 4G/LoRa backhaul |
| RS-485 hat | Isolated, surge-protected | 1 | Lightning protection is mandatory |
| Solenoid valves | 12 V DC latching, 1" | 2 (water, fertigation) | Normally closed |
| Flow meter | Pulse output, 0.5–30 L/min | 1 | Closes the loop on applied volume |
| Drip line | 16 mm, 2.2 L/h emitters, 30 cm spacing | plot-specific | **calibrate** discharge |
| Pressure regulator | 1 bar | 1 | Protects emitters |
| Fertigation tank | 100 L with venturi or dosing pump | 1 | Stock solution A/B |
| Enclosure | IP65, UV-stable | 1 | Ventilated, desiccant |
| Power | 50 W solar + 12 V 40 Ah battery | 1 | Survives 3 cloudy days |

---

## 3. Gateway installation

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip mosquitto-clients
git clone <repository> /opt/aiot && cd /opt/aiot
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Copy the trained bundle and the policy:

```bash
runs/main/final_model/forecast_bundle.pkl  → /opt/aiot/models/forecast_bundle.pkl
runs/main/bandit/policies/linucb.json      → /opt/aiot/models/linucb.json
```

Create `/etc/aiot/config.yaml` from `config/simulation.yaml` and replace the site block with the
real soil parameters:

```yaml
site:
  id: field_01
  field_capacity: 0.31      # calibrate
  wilting_point: 0.15       # calibrate
  saturation: 0.47
```

### Daily job

A cron entry (or systemd timer) runs at 14:05 local time:

```cron
5 14 * * * /opt/aiot/.venv/bin/python /opt/aiot/scripts/daily_decision.py >> /var/log/aiot.log 2>&1
```

`daily_decision.py` should:

1. read the Modbus registers and build one observation row with the same column names as the
   simulator;
2. load the bundle and policy once at start-up;
3. call `controller.decide(obs, day=season_day)`;
4. publish `controller.mqtt_payload(decision)` to `aiot/<site>/<plot>/command`;
5. append the decision to the ledger and to the rolling history CSV.

A minimal loop:

```python
from aiot.bandit import load_policy
from aiot.controller import ForecastService, HydraulicConfig, IrrigationController

bundle = ...  # pickle.load of forecast_bundle.pkl
service = ForecastService(bundle["model"], bundle["preprocessor"], bundle["feature_columns"],
                          history=history_df, name=bundle["fitted_name"])
policy = load_policy("models/linucb.json", n_arms=12, dim=16, config=cfg)
controller = IrrigationController(site, policy, cfg, forecast=service,
                                  hydraulics=HydraulicConfig(plot_area_m2=120))
decision = controller.decide(obs, day=season_day)
publish("aiot/field_01/P01/command", controller.mqtt_payload(decision))
```

---

## 4. MQTT contract

| Topic | Direction | Payload |
|---|---|---|
| `aiot/<site>/<plot>/sensor` | gateway → broker | raw sensor frame, one JSON object |
| `aiot/<site>/<plot>/command` | gateway → valve controller | see below |
| `aiot/<site>/<plot>/ack` | valve controller → gateway | applied volume, valve state, fault code |
| `aiot/<site>/<plot>/alert` | gateway → dashboard | shield intervention or sensor fault |

Command payload:

```json
{
  "plot_id": "field_01_P01",
  "ts": "2026-11-29T14:05:00Z",
  "valve": {"open": true, "minutes": 18.4, "target_mm": 4.0},
  "fertigation": {"open": true, "stock_ml": 600.0, "fraction": 0.5},
  "risk": {"p_theta30_2d": 0.62, "p_nutrient_stress_7d": 0.41},
  "guard": ["carrier_water"]
}
```

The valve controller must close both valves if no `ack` is received within the commanded runtime
plus 20 %, or if the flow meter reports zero flow for 60 seconds while a valve is open.

---

## 5. Sensor calibration

### Soil moisture

1. Take three volumetric samples per plot at 10, 20 and 30 cm.
2. Oven-dry at 105 °C for 24 h and compute gravimetric water content; multiply by bulk density.
3. Fit a two-point linear correction per probe: `θ_true = a·θ_raw + b`.
4. Repeat at the start of each season and after probe replacement.

### EC and pH

Use commercial reference solutions (1.413 dS/m and pH 4.01/7.00). Record the slope and offset in
the gateway configuration. Replace the pH electrode every 12–18 months.

### NPK

Ion-selective probes drift with temperature and soil moisture. Follow the manufacturer's two-point
calibration monthly, and cross-check against laboratory soil tests at transplanting, flowering and
harvest. Until a site-specific calibration exists, treat the nutrient index as an ordinal indicator
and keep the shield's conservative thresholds.

### Drip discharge

Measure the volume delivered by ten emitters over five minutes. Compute
`drip_flow_lph_per_m2 = mean_flow_Lph / emitter_spacing_m / row_spacing_m`. Update
`HydraulicConfig` and verify that a 4 mm command delivers 4 ± 0.5 mm.

---

## 6. Fail-safe behaviour

| Fault | Detection | Response |
|---|---|---|
| Sensor timeout | No frame by 14:15 | Hold last command, send alert, skip irrigation |
| Moisture out of range | θ < 0.05 or θ > 0.60 | Reject frame, use rule-based fallback with 50 % dose |
| NPK probe fault | Index < 0 or > 1.2 | Skip fertigation, keep irrigation |
| Valve no-flow | Flow meter < 0.2 L/min for 60 s | Close valve, alert, lock out for 6 h |
| Power loss | UPS/battery voltage < 11.5 V | Close valves (normally closed), park controller |
| Rain forecast ≥ 8 mm | Weather API or local forecast | Shield already suppresses irrigation |
| Weekly cap reached | Internal counter | Shield clamps to remaining allocation |

The controller must fail **closed** for water and **off** for nutrients; it must never fail open.

---

## 7. Model refresh

- Refit the forecasting model at the end of each season with the new season appended to the
  historical table.
- Retrain the bandit only after at least one full season of logged decisions at the site; before
  that, run the policy in shadow mode (log its proposed action, execute the rule-based action).
- Keep the previous bundle and policy for rollback. Version files as
  `forecast_bundle_<season>.pkl` and `linucb_<season>.json`.
- Re-run the unit tests and a quick pipeline after any code change.

Shadow-mode evaluation is strongly recommended for the first season: it produces the counterfactual
logs needed to compare the learned policy against farmer practice without risking the crop.

---

## 8. Commissioning checklist

- [ ] Soil moisture, EC, pH and NPK probes calibrated and values plausible for 48 h.
- [ ] Drip discharge measured and `HydraulicConfig` updated.
- [ ] Valve command tested manually; flow meter and ack verified.
- [ ] Rain-skip and saturated-soil rules tested by injecting synthetic frames.
- [ ] Weekly caps tested by replaying a high-demand week.
- [ ] Power backup tested by disconnecting mains for 10 minutes.
- [ ] Decision ledger writable and rotated.
- [ ] Alert channel (SMS/Telegram/dashboard) receives a test message.
- [ ] Shadow mode run for at least two weeks; proposed and executed actions compared.
- [ ] Agronomist signs off on the nutrient thresholds for the local variety.

---

## 9. Security and data protection

- Use a per-site MQTT username and ACL; never ship a shared broker password.
- Enable TLS on the broker and pin the CA on the gateway.
- Keep the decision ledger and sensor history on the gateway; upload only aggregates unless the
  farmer consents to raw data sharing.
- Do not store farmer names, phone numbers or plot coordinates in the model bundle.
- Rotate credentials when a device is replaced or lost.
