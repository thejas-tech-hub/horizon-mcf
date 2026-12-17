# HORIZON-MCF

HORIZON-MCF simulates a delivery fleet, decides how far to trust each zone’s demand forecasts and uses min-cost flow to move idle vans where they can help.

**Team AlgoRythms** · Thejas J, Abhijith Bhat and Dhul Kifl

**Perceptron Hackathon 2026 finalists** · IIT Bombay × Optiver · Theme 4, Problem 7 · Dynamic Multi-Agent Resource Allocation

![In the live simulator, a fivefold demand-rate shock cuts zone 6’s trusted horizon from five steps to zero. The dispatcher sends 18 vans and the queue falls as they arrive.](docs/assets/github-preview.gif)

## Why the forecast matters

A van leaving one neighbourhood cannot serve orders on the way to another. Move too early and a one-off spike can leave the wrong zone short. Wait too long and a sustained surge builds a queue.

In the preview, **56 vans serve eight zones**. Zone 6 suddenly receives requests at five times its usual Poisson rate. The next observation is far outside the one-step forecast’s usual error range. The planner switches to the latest observation in that zone while the other zones keep their own forecasts. The dispatcher sends 18 vans, but even the fastest take a step to arrive.

## How a dispatch decision works

![Two-stage dispatch loop. Fleet observations feed the adaptive planner, which passes vehicle targets to the fair dispatcher. Travel and service update queues for the next step.](docs/assets/architecture.svg)

1. **Forecast and check trust.** Each zone has five online recursive least squares models, one per lead. As observations arrive, the [Trust Gate](src/horizon_mcf/forecasting/trust_gate.py) scores earlier forecasts against rolling error thresholds. Each lead needs 20 matured errors. Trust starts at zero and can reach five steps at step 25. If lead three fails, only leads one and two count. The planner uses the latest reading for the remaining three.
2. **Set targets.** [Adaptive Conformal Inference](src/horizon_mcf/forecasting/targets.py) adds a buffer for cumulative demand errors. The planner normalises discounted demand by the sum of its weights, spreads the queue and buffer over the planning window, and accounts for service capacity. A van arriving at step *j* within a window of length *H* earns (*H* − *j* + 1) / *H* of a van’s capacity.
3. **Round and route.** The [dispatcher](src/horizon_mcf/allocator/) blends 80% planner share with 20% immediate workload share. The fairness floor applies **before rounding**. Hamilton’s largest-remainder method assigns the exact idle fleet and can give a small quota zero vans. OR-Tools minimises total nominal travel time for those fixed destination totals and idle supplies.

The [PettingZoo simulator](src/horizon_mcf/simulator/) supports seeded Poisson demand, queues, one-to-four-step nominal trips and optional one-step delays. Controllers receive read-only [FleetObservation](src/horizon_mcf/contracts.py) data. The evaluator uses actual demand for service and scoring. A separate clairvoyant reference has access to scheduled expected rates.

[Step-by-step state contract](docs/state_contract.md) · [Design decisions D1–D8](docs/decisions.md)

## Quick start

Use Python 3.11. The Finals setup targeted 3.11.9. These commands were also checked on 3.11.15 on macOS.

```bash
git clone https://github.com/thejas-tech-hub/horizon-mcf.git
cd horizon-mcf
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/run_demo.py
```

The FastAPI dashboard opens at `http://127.0.0.1:8000`. Once installed, it runs offline with local Plotly assets. To skip automatic browser launch, run `python scripts/run_demo.py --no-browser --port 8000`. Stop the server with Ctrl+C.

### Try the dashboard

- **Replay the preview.** In **Live Prototype**, choose **1. Calm**, select **Z6** and click **Inject Shock**. At dashboard step 47 the five trust arcs go dark. Follow the arrows and use **+1** to watch the backlog change. The 5× multiplier applies to the arrival rate. Individual samples vary.
- **Try a short burst.** Reset, choose a zone and click **Inject Spike** for a one-step 4× rate change. The guided **Spike Check** uses a separate preset. **Next Step** walks through all four guided scenes.
- **Compare policies.** Change the **Live Race** dropdown. The demo replays the same seed and injections for the selected baseline. Compare the entire queue trace, including the initial cost of moving vans.
- **Inspect a decision.** Open **Trust X-Ray** for forecast errors, thresholds, trusted steps, the uncertainty buffer and target calculation. **Benchmark Evidence** shows the recorded experiments, including scaling and stress results.

## Held-out simulation results

HORIZON-MCF achieved higher episode fulfilment than ProportionalGreedy in **178 of 180 matched scenario–seed pairs**, with two ties. A win counts any strict improvement. The mean difference shows its size in percentage points (pp).

| Scenario | Wins / pairs | Mean gain (pp) | Wilcoxon p |
|---|---:|---:|---:|
| Stable | 30 / 30 | +0.200 | 1.86 × 10⁻⁹ |
| Drift | 30 / 30 | +0.150 | 1.86 × 10⁻⁹ |
| Shock | 30 / 30 | +0.416 | 1.86 × 10⁻⁹ |
| Shock in drift | 30 / 30 | +0.092 | 1.86 × 10⁻⁹ |
| False alarm | 29 / 30 | +0.173 | 3.73 × 10⁻⁹ |
| Long run | 29 / 30 | +0.012 | 3.73 × 10⁻⁹ |

The [five standard scenarios](experiments/results/finals_test_30seed/raw_episodes.csv) and [5,000-step long run](experiments/results/finals_long_run_30seed/raw_episodes.csv) each use seeds 1000–1029. The paired signed-rank tests are two-sided and unadjusted, with zero differences removed. The preview uses seed 42 and a manual injection, separate from these tests.

- **Same routing solver, different targets.** In the sustained shock, the mean whole-episode queue slope was 0.0173 requests per step for HORIZON-MCF and 0.1354 for ProportionalMCF. The latter slope was 7.8 times as steep. Across scenarios, mean Jain fairness ranged from 0.9518 to 0.9844 and 0.8643 to 0.9125 respectively.
- **Recovery.** HORIZON-MCF recovered in 70% of sustained-shock runs, averaging 79.4 steps among those that recovered. Fixed-H5 recovered in 63% (91.3 steps), CUSUMReset in 57% (122.8), FastRLS in 60% (133.0) and MaxMinFairShare in 3%. Unrecovered episodes are right-censored. The [runner](src/horizon_mcf/runner/loop.py) requires three consecutive steps within two percentage points of the pre-shock baseline or better.
- **Calibration.** Scenario means for empirical ACI coverage ranged from 90.06% to 90.22% against a 90% target. This measures uncertainty coverage. In the long run before the first shock, the post-warm-up false-alarm rate averaged 0.140% versus 0.710% for CUSUMReset.
- **Phase checks.** The [standard](experiments/results/finals_test_30seed/central_claim_report.csv) and [long-run](experiments/results/finals_long_run_30seed/central_claim_report.csv) reports show 21 of 23 phases meeting the two-percentage-point non-inferiority margin against validation-selected Fixed-H policies. Both misses were one-step outliers in `false_alarm`.

### Scaling and stress tests

**[Isolated timing](experiments/results/scalability/scalability_summary.md).** On Windows AMD64 with Python 3.11.9, p95 planning plus dispatch time rose from 1.61 ms at 8 zones and 48 vehicles to 30.46 ms at 100 zones and 600 vehicles. Each of five sizes used seed 42, 30 warm-ups and 100 timed decisions on synthetic observations. No conservation violations were recorded. Timings depend on hardware and exclude observation generation, full simulator steps and dashboard rendering.

**[Supplementary stress](experiments/results/stress_analysis/stress_summary.md).** Seeds 2000–2014 used 350 steps with a change at step 150. With stale forecasts, trust in the affected zone fell to zero within ten steps on all 15 seeds. Post-shock fulfilment averaged 99.5606% versus 99.6623% for Fixed-H5 (paired Wilcoxon p = 0.465). Neither recovered on any seed. With a tight-capacity spatial inversion, both recovered on all 15 seeds.

## Reproduce the evaluation

Run `python -m pytest -v` from the activated environment. The [standard validation](experiments/results/val_audit_10seed/phase_metrics.csv) seeds 0–9 and [long-run validation](experiments/results/val_long_run_5seed/phase_metrics.csv) seeds 0–4 select the Fixed-H comparator per phase. Keep held-out seeds separate from development.

The Finals core was frozen at `52d3ff1`. The long-run test and stress CSVs record `1b4f55a`, which has the same core. D8 also attributes scaling to that revision, although the [timing CSV](experiments/results/scalability/scalability_results.csv) has no commit column. Check the core against your checkout and the later revision in Bash or Zsh.

```bash
core=(src/horizon_mcf/{contracts.py,simulator,forecasting,allocator,runner})
git diff --exit-code 52d3ff1 -- "${core[@]}"
git diff --exit-code 52d3ff1 1b4f55a -- "${core[@]}"
```

<details>
<summary>Run fresh experiments outside the locked result directories (Bash)</summary>

The full suite includes 5,000-step episodes and can take considerable time. Run from the repository root. These commands create a new temporary output directory and use the bundled validation tables for test comparisons.

```bash
out=$(mktemp -d)
echo "$out"
standard="stable drift shock shock_in_drift false_alarm"
python scripts/run_benchmarks.py --split validation --scenarios $standard \
  --controllers Fixed-H0 Fixed-H1 Fixed-H2 Fixed-H3 Fixed-H4 Fixed-H5 \
  --no-plots --output "$out/validation"
python scripts/run_benchmarks.py --split validation --scenarios long_run --num-seeds 5 \
  --controllers Fixed-H0 Fixed-H1 Fixed-H2 Fixed-H3 Fixed-H4 Fixed-H5 \
  --no-plots --output "$out/validation-long"
python scripts/run_benchmarks.py --split test --scenarios $standard \
  --val-phase-csv experiments/results/val_audit_10seed/phase_metrics.csv \
  --output "$out/test"
python scripts/run_benchmarks.py --split test --scenarios long_run \
  --val-phase-csv experiments/results/val_long_run_5seed/phase_metrics.csv \
  --output "$out/test-long"
python scripts/run_scalability.py --output "$out/scaling"
python scripts/run_stress_analysis.py --output "$out/stress"
```

</details>

## Limitations and future work

The evidence comes from synthetic cities. Real travel times, driver constraints and demand noise could change the results. A single bad lead can shorten the horizon even when later forecasts would help. The flow solver optimises the current dispatch for fixed targets. Future evaluation could test real trip traces and multi-step routing. Residual PPO and NYC Taxi replay were deferred under D7.

## Contributors

| Team AlgoRythms | Contributions |
|---|---|
| Thejas J | Contracts, fairness and min-cost flow, integration runner and paired evaluation |
| Abhijith Bhat | Fleet simulation, Poisson demand, scenario calibration, rule-based baselines, clairvoyant reference, observation isolation, scaling, stress tests and documentation |
| Dhul Kifl | Multi-lead forecasting, Trust Gate, conformal buffer, vehicle targets and offline dashboard |

See the [project status ledger](PROJECT_CONTEXT.md) for module ownership and evaluation scope.
