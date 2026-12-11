# Benchmark Summary (`split=test`, `n_seeds=30`, `git=1b4f55a`)

All intervals are **means ± exact Student-t 95% CIs** (`t.ppf(0.975, df=n-1) * s / sqrt(n)`).
*Right-censored: mean ± Student-t 95% CI is conditional on recovered episodes only, alongside `% rec`.*

| Scenario | Controller | Fulfilment | Recovery Steps (among recovered) | Jain's Index | False Alarm | Detection Delay | ACI Cov. | Queue Slope | p95 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| long_run | ProportionalGreedy | 0.9999 ± 0.0000 | 213.2 ± 4.1 (100% rec) | 0.9108 ± 0.0009 | N/A | N/A | N/A | 0.0014 ± 0.0004 | 0.10 ± 0.01 |
| long_run | ProportionalMCF | 0.9999 ± 0.0000 | 211.4 ± 2.5 (100% rec) | 0.8643 ± 0.0032 | N/A | N/A | N/A | 0.0010 ± 0.0003 | 0.19 ± 0.01 |
| long_run | MaxMinFairShare | 1.0000 ± 0.0000 | 214.1 ± 3.1 (100% rec) | 0.9773 ± 0.0019 | N/A | N/A | N/A | 0.0009 ± 0.0002 | 0.11 ± 0.00 |
| long_run | HORIZON-MCF | 1.0000 ± 0.0000 | 205.5 ± 9.7 (100% rec) | 0.9844 ± 0.0005 | 0.0014 ± 0.0003 | 0.4 ± 0.2 | 0.9011 ± 0.0019 | 0.0001 ± 0.0001 | 2.00 ± 0.57 |
| long_run | Fixed-H0 | 0.9999 ± 0.0000 | 232.1 ± 5.2 (100% rec) | 0.8699 ± 0.0037 | N/A | N/A | 0.9012 ± 0.0019 | 0.0023 ± 0.0005 | 8.92 ± 1.00 |
| long_run | Fixed-H1 | 0.9999 ± 0.0000 | 222.3 ± 5.0 (100% rec) | 0.8989 ± 0.0036 | N/A | N/A | 0.9012 ± 0.0019 | 0.0016 ± 0.0005 | 9.68 ± 0.44 |
| long_run | Fixed-H2 | 1.0000 ± 0.0000 | 212.4 ± 1.4 (100% rec) | 0.9336 ± 0.0030 | N/A | N/A | 0.9011 ± 0.0019 | 0.0009 ± 0.0004 | 7.48 ± 1.28 |
| long_run | Fixed-H3 | 1.0000 ± 0.0000 | 209.5 ± 1.9 (100% rec) | 0.9615 ± 0.0016 | N/A | N/A | 0.9010 ± 0.0019 | 0.0002 ± 0.0002 | 9.27 ± 0.16 |
| long_run | Fixed-H4 | 1.0000 ± 0.0000 | 209.4 ± 1.8 (100% rec) | 0.9779 ± 0.0009 | N/A | N/A | 0.9010 ± 0.0019 | -0.0000 ± 0.0001 | 7.90 ± 1.26 |
| long_run | Fixed-H5 | 1.0000 ± 0.0000 | 206.4 ± 7.1 (100% rec) | 0.9849 ± 0.0005 | N/A | N/A | 0.9010 ± 0.0019 | -0.0000 ± 0.0001 | 1.67 ± 0.03 |
| long_run | FastRLS | 1.0000 ± 0.0000 | 214.8 ± 2.4 (100% rec) | 0.9858 ± 0.0004 | 0.0000 ± 0.0000 | N/A | 0.9010 ± 0.0019 | 0.0002 ± 0.0001 | 1.33 ± 0.02 |
| long_run | CUSUMReset | 1.0000 ± 0.0000 | 220.5 ± 7.2 (100% rec) | 0.9734 ± 0.0009 | 0.0071 ± 0.0007 | 0.1 ± 0.1 | 0.9010 ± 0.0019 | 0.0006 ± 0.0003 | 1.58 ± 0.02 |
| long_run | ClairvoyantOracle | 1.0000 ± 0.0000 | 200.4 ± 9.9 (100% rec) | 0.9862 ± 0.0006 | 0.0000 ± 0.0000 | N/A | N/A | 0.0002 ± 0.0001 | 0.33 ± 0.02 |

## Oracle Capture Ratios

*ClairvoyantOracle is an unbuffered expected-rate stochastic reference (using true Poisson means without ACI); values greater than 1.0 occur when ACI-buffered planners serve slightly more realized orders on finite samples.*

| Scenario | Controller | Fulfilment | oracle_capture_vs_greedy | oracle_capture_vs_propmcf |
|---|---|---:|---:|---:|
| long_run | ProportionalGreedy | 0.9999 | 0.0000 | 0.0807 |
| long_run | ProportionalMCF | 0.9999 | -0.0877 | 0.0000 |
| long_run | MaxMinFairShare | 1.0000 | 0.8917 | 0.9005 |
| long_run | HORIZON-MCF | 1.0000 | 0.9932 | 0.9937 |
| long_run | Fixed-H0 | 0.9999 | 0.3266 | 0.3809 |
| long_run | Fixed-H1 | 0.9999 | 0.5516 | 0.5878 |
| long_run | Fixed-H2 | 1.0000 | 0.7530 | 0.7729 |
| long_run | Fixed-H3 | 1.0000 | 0.8715 | 0.8818 |
| long_run | Fixed-H4 | 1.0000 | 0.9577 | 0.9611 |
| long_run | Fixed-H5 | 1.0000 | 1.0067 | 1.0062 |
| long_run | FastRLS | 1.0000 | 1.0067 | 1.0062 |
| long_run | CUSUMReset | 1.0000 | 0.9644 | 0.9673 |
| long_run | ClairvoyantOracle | 1.0000 | 1.0000 | 1.0000 |

## Central Claim: Phase-Level Non-Inferiority vs. Best Fixed-H

Best `Fixed-H` per phase was pre-selected on an external validation split.

| Scenario | Phase | Target | Best Fixed-H | Target Mean | Fixed Mean | Mean Diff | 95% Student-t CI | Wilcoxon p | Win Rate | Non-Inf (2pp) | Beats Fixed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| long_run | calm | HORIZON-MCF | Fixed-H5 | 0.9999 | 0.9999 | -0.0000 | [-0.0000, +0.0000] | 0.8926 | 23.3% | PASS | NO |
| long_run | drift | HORIZON-MCF | Fixed-H5 | 0.9999 | 0.9999 | -0.0000 | [-0.0000, +0.0000] | 0.6772 | 16.7% | PASS | NO |
| long_run | shock_impact | HORIZON-MCF | Fixed-H5 | 0.9962 | 0.9960 | +0.0002 | [-0.0001, +0.0004] | 0.1772 | 63.3% | PASS | NO |
| long_run | recovery | HORIZON-MCF | Fixed-H4 | 1.0000 | 0.9999 | +0.0000 | [+0.0000, +0.0001] | 7.248e-05 | 53.3% | PASS | YES |
| long_run | opposite_drift | HORIZON-MCF | Fixed-H5 | 1.0000 | 1.0000 | -0.0000 | [-0.0000, +0.0000] | 0.4548 | 20.0% | PASS | NO |
| long_run | second_shock_impact | HORIZON-MCF | Fixed-H5 | 0.9965 | 0.9965 | -0.0000 | [-0.0002, +0.0002] | 0.6239 | 50.0% | PASS | NO |
| long_run | second_recovery | HORIZON-MCF | Fixed-H5 | 1.0000 | 1.0000 | -0.0000 | [-0.0000, +0.0000] | 0.2312 | 20.0% | PASS | NO |
