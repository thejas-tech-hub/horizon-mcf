# HORIZON-MCF

HORIZON-MCF forecasts demand and reallocates idle vehicles across a city. It adjusts how far ahead it plans in each zone as forecast errors change, then uses min-cost flow to route the available fleet.

**Team AlgoRythms** · Thejas J, Abhijith Bhat, Dhul Kifl

**Perceptron Hackathon 2026 Finals** · Theme 4, Problem 7 · Dynamic Multi-Agent Resource Allocation · IIT Bombay × Optiver · December 15–18, 2026

## Two-stage architecture

1. **Forecast and set targets.** Online recursive least squares (RLS) predicts each zone’s next five steps. The trust gate starts at $H=0$ and earns trust one lead at a time as forecast errors mature. It can reach $H=5$ at step 25 under the default 20-sample warm-up. Beyond the trusted horizon, the planner uses the latest observation. Adaptive Conformal Inference (ACI) adds a buffer for cumulative demand errors. The target uses a stationary-normalized discounted mean, spreads the queue and buffer over the planning window, and credits incoming vehicles in proportion to the time they can serve after their ETA.
2. **Round targets and route vehicles.** The dispatcher blends a 20% immediate workload share with an 80% planner share, then uses Hamilton largest-remainder rounding to assign the exact idle fleet. The **continuous pre-rounding 20% fairness floor** is relative to the workload share. A small quota can round to zero vehicles. OR-Tools finds the minimum total nominal travel time conditional on the rounded destination totals and current idle supplies.

The PettingZoo simulator has eight to ten zones, one- to four-step nominal transit times, and noisy Poisson demand. Compound scenarios also sample one-step transit delays. Policies consume `FleetObservation`. Trusted evaluators can read the ground-truth snapshot through `current_state` or `step_dispatch()`.

Stage 3 Residual PPO and NYC Taxi replay are deferred future work under D7. [Frozen design decisions](docs/decisions.md)

## Locked 30-seed Finals evidence

The held-out protocol uses core commit `52d3ff1` and `TEST_SEEDS = 1000..1029` across six pre-registered scenarios. The table reports paired episode fulfilment against ProportionalGreedy from a replay of the frozen checkout. Wins count strict improvements. The p-values are from the two-sided paired Wilcoxon signed-rank test.

| Scenario | HORIZON-MCF wins | Wilcoxon p |
|---|---:|---:|
| Stable | 30/30 (100%) | 1.86 × 10⁻⁹ |
| Drift | 30/30 (100%) | 1.86 × 10⁻⁹ |
| Shock | 30/30 (100%) | 1.86 × 10⁻⁹ |
| Shock in drift | 30/30 (100%) | 1.86 × 10⁻⁹ |
| False alarm | 29/30 (96.7%) | 3.73 × 10⁻⁹ |
| Long run | 29/30 (96.7%) | 3.73 × 10⁻⁹ |

- **Common-dispatcher comparison.** On the sustained shock, HORIZON-MCF’s mean queue slope was **0.0173 requests per step** versus **0.1354** for ProportionalMCF, a **7.8×** reduction. Mean Jain fairness across the six scenarios ranged from **0.9518 to 0.9844** versus **0.8643 to 0.9125**. Both policies use the same routing optimizer and Hamilton rounding, so this comparison captures the effect of their different vehicle targets under common routing.
- **Shock recovery.** Recovery averaged **79.4 steps among the 70% of HORIZON-MCF episodes that recovered**. CUSUMReset averaged **122.8 steps (57% recovered)**, Fixed-H5 **91.3 (63%)**, and FastRLS **133.0 (60%)**. MaxMinFairShare recovered in **3%** of episodes. Unrecovered episodes are right-censored.
- **Long-run false alarms.** In the post-warm-up period before the first shock of the 5,000-step scenario, the gate’s mean false-alarm rate was **0.140%** versus **0.710%** for CUSUMReset, about **5.06× lower**.
- **Coverage and phase performance.** Mean empirical ACI coverage by scenario was **90.06%–90.22%** against a 90% target. The team’s locked phase analysis reported **21 of 23 phases** passing the two-percentage-point non-inferiority margin against the Fixed-H policy selected for each phase on validation seeds. The two misses were the one-step outlier phases in `false_alarm`.

## Setup

Use **Python 3.11.9** for the Finals setup. With that version installed as `python3.11`, run from the repository root.

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
pytest -v
```

## Run the evaluations

### Held-out benchmarks

Verify the frozen core and select each phase’s Fixed-H comparator using validation seeds `0..9`. The second command runs all six held-out scenarios and writes a fresh reproduction.

```bash
git diff --exit-code 52d3ff1 -- src/horizon_mcf/
python scripts/run_benchmarks.py --split validation \
  --controllers Fixed-H0 Fixed-H1 Fixed-H2 Fixed-H3 Fixed-H4 Fixed-H5 \
  --no-plots --output experiments/results/finals_validation
python scripts/run_benchmarks.py --split test \
  --val-phase-csv experiments/results/finals_validation/phase_metrics.csv \
  --output experiments/results/finals_reproduction
```

### Isolated scalability

This measures Stage 1, Stage 2, and total decision latency at $N=8, 15, 30, 50, 100$ on synthetic fleet snapshots. Each city has 30 warm-up steps and 100 timed steps. Results include p50, p95, and exact integer flow conservation.

```bash
python scripts/run_scalability.py --output experiments/results/scalability
```

The output directory contains `scalability_results.csv`, `scalability_summary.md`, and a 300-DPI `scalability_latency.png`.

### Supplementary Stress Analysis

The stale-forecast shock and tight-capacity spatial inversion use seeds **2000..2014**, separate from the six locked Finals scenarios. The report includes paired 95% Student-t intervals, Wilcoxon p-values, post-shock fulfilment, queue slope, Jain’s index, and recovery.

```bash
python scripts/run_stress_analysis.py --output experiments/results/stress_analysis
```

The output directory contains `stress_results.csv`, `stress_summary.md`, and a 300-DPI `stress_comparison.png`. On the stale-forecast run the gate reached $H=0$ within ten steps on all 15 seeds. HORIZON-MCF and Fixed-H5 both recovered on 0 of 15 seeds, with post-shock fulfilment of 99.5606% and 99.6623%, respectively.

## Offline Streamlit dashboard

Install Streamlit and generate the reports before going offline. The following launcher builds a temporary dashboard that opens the saved tables and plots from disk. Run it from the repository root and open `http://127.0.0.1:8501`.

```bash
python -m pip install -c requirements.txt "streamlit==1.41.1" "pyarrow==18.1.0"
dashboard_dir=$(mktemp -d)
cat > "$dashboard_dir/dashboard.py" <<'PY'
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="HORIZON-MCF evidence", layout="wide")
st.title("HORIZON-MCF evidence")
reports = {
    "Held-out Finals": ("finals_reproduction", "raw_episodes.csv", "plots"),
    "Scalability": ("scalability", "scalability_results.csv", "."),
    "Supplementary stress": ("stress_analysis", "stress_results.csv", "."),
}
directory, csv_name, plot_directory = reports[st.selectbox("Report", list(reports))]
report = Path("experiments/results") / directory
if (report / csv_name).is_file():
    st.dataframe(pd.read_csv(report / csv_name), hide_index=True)
    for plot in sorted((report / plot_directory).glob("*.png")):
        st.image(str(plot))
else:
    st.info("Generate this report from the repository root to view it here.")
PY
python -m streamlit run "$dashboard_dir/dashboard.py" \
  --server.address=127.0.0.1 --server.headless=true --browser.gatherUsageStats=false
```

See the [project status ledger](PROJECT_CONTEXT.md) for module owners and evaluation status.
