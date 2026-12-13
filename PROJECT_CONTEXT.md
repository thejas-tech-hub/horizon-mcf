# HORIZON-MCF project status

Team AlgoRythms · Perceptron Hackathon 2026 Finals · Theme 4, Problem 7 · IIT Bombay × Optiver

The Finals evaluation uses the core tree from **`52d3ff1`** (206 automated tests at the pre-dashboard freeze milestone). Including the scalability, stress, and offline FastAPI dashboard suites, the current repository has **227 automated tests**, verified on Python 3.11.15. The Finals setup targets Python 3.11.9. [Setup and run commands](README.md)

## Modules

| Module | Finals status | Owner |
|---|---|---|
| Contracts | Implemented and tested. Read-only fleet observations, integer dispatch actions, and evaluation types. | Thejas J |
| Stage 1 RLS forecasters | Implemented and tested. Online forecasts for leads 1 through 5 in every zone. | Dhul Kifl |
| Stage 1 trust gate | Implemented and tested. Earned per-lead cold-start trust, rolling error calibration, and freeze/recovery behavior. | Dhul Kifl |
| Stage 1 ACI and targets | Implemented and tested. Cumulative-demand safety buffer, stationary-normalized targets, and fractional ETA arrival credit. | Dhul Kifl |
| Stage 2 fairness and MCF | Implemented and tested. Continuous 20% pre-rounding floor, Hamilton rounding, and integer minimum-cost routing for fixed targets. | Thejas J |
| PettingZoo simulator | Implemented and tested. Fleet conservation, seeded demand and transit, and evaluation-only ground truth. | Abhijith Bhat |
| Demand catalog and clairvoyant reference | Implemented and tested. Six calibrated regimes, phase windows, and a privileged expected-rate planner. | Abhijith Bhat |
| Rule-based baselines | Implemented and tested. ProportionalGreedy, ProportionalMCF, and MaxMinFairShare. | Abhijith Bhat |
| Integration and locked benchmark runner | Implemented and tested. Episode evaluation, fixed-horizon and adaptive ablations, paired statistics, censored recovery, and phase non-inferiority. | Thejas J |
| Supplementary evidence | Implemented and tested. Isolated scalability to 100 zones and paired stress analysis with a separate seed cohort. | Abhijith Bhat |
| Offline dashboard | Implemented and tested. 100% offline FastAPI + local Plotly.js 3-tab Mission-Control UI (`python scripts/run_demo.py`). | Dhul Kifl |
| Stage 3 Residual PPO and NYC Taxi replay | Deferred under D7. | Future work |

## Frozen decisions

| Decision | Finals interpretation |
|---|---|
| D1 | The MVP couples Stage 1 forecasting and target construction to Stage 2 integer MCF. |
| D2 | The 20% workload share is a continuous pre-rounding fairness floor. Hamilton rounding can assign zero vehicles to small quotas. |
| D3 | Controllers receive read-only observations. Ground-truth zone demand is reserved for evaluation. PettingZoo agent infos expose the step and aggregate metrics. |
| D4 | Stage 2 solves static transportation at each step. The objective minimizes nominal travel time conditional on rounded integer destinations and current idle supplies. |
| D5 | Discounted demand uses the sum of weights for normalization. An ETA of $j$ within horizon $H$ earns $(H-j+1)/H$ capacity credit. |
| D6 | Each lead earns trust after 20 matured residuals. False-alarm diagnostics mask the first 25 steps for the default five-lead planner. |
| D7 | Residual PPO and NYC Taxi replay are deferred. Finals evidence focuses on Stage 1–2 evaluation, ablations, statistical reporting, and an offline demo. |
| D8 | Core modules remain strictly frozen at `52d3ff1`; locked CSVs stamped `1b4f55a` (`finals_long_run_30seed`, `scalability`, `stress_analysis`) have an empty core diff against `52d3ff1`, confirming byte-identical frozen-core execution. |

[Architecture and design decisions](docs/decisions.md)

## Evidence and provenance

| Run | Seeds and scope |
|---|---|
| Validation | Seeds 0–9 (`experiments/results/val_audit_10seed/`) select Fixed-H comparators per phase across the five standard regimes; seeds 0–4 (`experiments/results/val_long_run_5seed/`) select comparators for `long_run`. |
| Locked Finals | Seeds 1000–1029 across stable, drift, shock, shock in drift, false alarm, and the 5,000-step long run. The README records the frozen-checkout comparisons and attributes the locked phase summary to the team’s report. |
| Scalability | Seed 42, five city sizes from 8 to 100 zones, 30 warm-up and 100 measured decisions per size. |
| Supplementary stress | Seeds 2000–2014, 350 steps per episode, change at step 150. The stale-forecaster shock and tight-capacity inversion are separate from the locked Finals series. |

CSV summaries and 300-DPI plots are reproducible from the documented commands and written under `experiments/results/`. The early one-zone prototype was exploratory and is excluded from the Finals evidence.
