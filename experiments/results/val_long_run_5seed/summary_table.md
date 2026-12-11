# Benchmark Summary (`split=validation`, `n_seeds=5`, `git=52d3ff1`)

All intervals are **means ± exact Student-t 95% CIs** (`t.ppf(0.975, df=n-1) * s / sqrt(n)`).
*Right-censored: mean ± Student-t 95% CI is conditional on recovered episodes only, alongside `% rec`.*

| Scenario | Controller | Fulfilment | Recovery Steps (among recovered) | Jain's Index | False Alarm | Detection Delay | ACI Cov. | Queue Slope | p95 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| long_run | ProportionalGreedy | 0.9998 ± 0.0002 | 216.8 ± 11.7 (100% rec) | 0.9077 ± 0.0016 | N/A | N/A | N/A | 0.0012 ± 0.0021 | 0.11 ± 0.02 |
| long_run | ProportionalMCF | 0.9998 ± 0.0001 | 210.8 ± 4.8 (100% rec) | 0.8630 ± 0.0087 | N/A | N/A | N/A | 0.0009 ± 0.0016 | 0.19 ± 0.01 |
| long_run | MaxMinFairShare | 1.0000 ± 0.0000 | 217.8 ± 8.3 (100% rec) | 0.9780 ± 0.0042 | N/A | N/A | N/A | 0.0010 ± 0.0010 | 0.11 ± 0.01 |
| long_run | HORIZON-MCF | 1.0000 ± 0.0000 | 212.2 ± 7.9 (100% rec) | 0.9841 ± 0.0011 | 0.0013 ± 0.0007 | 0.2 ± 0.6 | 0.8998 ± 0.0001 | -0.0000 ± 0.0005 | 1.56 ± 0.14 |
| long_run | Fixed-H0 | 0.9999 ± 0.0001 | 237.0 ± 13.4 (100% rec) | 0.8625 ± 0.0084 | N/A | N/A | 0.8999 ± 0.0001 | 0.0025 ± 0.0015 | 1.72 ± 0.13 |
| long_run | Fixed-H1 | 1.0000 ± 0.0000 | 224.2 ± 4.8 (100% rec) | 0.8923 ± 0.0087 | N/A | N/A | 0.8999 ± 0.0001 | 0.0015 ± 0.0013 | 3.79 ± 2.69 |
| long_run | Fixed-H2 | 0.9999 ± 0.0001 | 220.4 ± 19.0 (100% rec) | 0.9293 ± 0.0070 | N/A | N/A | 0.8998 ± 0.0001 | 0.0008 ± 0.0010 | 2.10 ± 0.68 |
| long_run | Fixed-H3 | 1.0000 ± 0.0000 | 215.4 ± 9.8 (100% rec) | 0.9598 ± 0.0034 | N/A | N/A | 0.8998 ± 0.0001 | 0.0001 ± 0.0011 | 1.63 ± 0.17 |
| long_run | Fixed-H4 | 1.0000 ± 0.0000 | 209.2 ± 5.9 (100% rec) | 0.9775 ± 0.0020 | N/A | N/A | 0.8998 ± 0.0001 | -0.0001 ± 0.0005 | 1.71 ± 0.37 |
| long_run | Fixed-H5 | 1.0000 ± 0.0000 | 207.6 ± 3.4 (100% rec) | 0.9846 ± 0.0011 | N/A | N/A | 0.8998 ± 0.0001 | -0.0000 ± 0.0005 | 1.74 ± 0.35 |
| long_run | FastRLS | 1.0000 ± 0.0000 | 216.6 ± 8.3 (100% rec) | 0.9855 ± 0.0008 | 0.0000 ± 0.0000 | N/A | 0.8998 ± 0.0001 | 0.0002 ± 0.0005 | 1.39 ± 0.15 |
| long_run | CUSUMReset | 1.0000 ± 0.0000 | 225.8 ± 24.6 (100% rec) | 0.9723 ± 0.0029 | 0.0085 ± 0.0011 | 0.0 ± 0.0 | 0.8998 ± 0.0002 | 0.0004 ± 0.0013 | 1.51 ± 0.04 |
| long_run | ClairvoyantOracle | 1.0000 ± 0.0000 | 171.6 ± 94.9 (100% rec) | 0.9859 ± 0.0013 | 0.0000 ± 0.0000 | N/A | N/A | 0.0002 ± 0.0004 | 0.32 ± 0.05 |

## Oracle Capture Ratios

*ClairvoyantOracle is an unbuffered expected-rate stochastic reference (using true Poisson means without ACI); values greater than 1.0 occur when ACI-buffered planners serve slightly more realized orders on finite samples.*

| Scenario | Controller | Fulfilment | oracle_capture_vs_greedy | oracle_capture_vs_propmcf |
|---|---|---:|---:|---:|
| long_run | ProportionalGreedy | 0.9998 | 0.0000 | -0.0251 |
| long_run | ProportionalMCF | 0.9998 | 0.0244 | 0.0000 |
| long_run | MaxMinFairShare | 1.0000 | 1.0000 | 1.0000 |
| long_run | HORIZON-MCF | 1.0000 | 1.0165 | 1.0170 |
| long_run | Fixed-H0 | 0.9999 | 0.4875 | 0.4747 |
| long_run | Fixed-H1 | 1.0000 | 0.7271 | 0.7203 |
| long_run | Fixed-H2 | 0.9999 | 0.6942 | 0.6865 |
| long_run | Fixed-H3 | 1.0000 | 0.9338 | 0.9322 |
| long_run | Fixed-H4 | 1.0000 | 1.0083 | 1.0085 |
| long_run | Fixed-H5 | 1.0000 | 1.0083 | 1.0085 |
| long_run | FastRLS | 1.0000 | 1.0165 | 1.0169 |
| long_run | CUSUMReset | 1.0000 | 0.9752 | 0.9746 |
| long_run | ClairvoyantOracle | 1.0000 | 1.0000 | 1.0000 |

## Central Claim: Phase-Level Non-Inferiority vs. Best Fixed-H

Best `Fixed-H` per phase was selected on this split.

| Scenario | Phase | Target | Best Fixed-H | Target Mean | Fixed Mean | Mean Diff | 95% Student-t CI | Wilcoxon p | Win Rate | Non-Inf (2pp) | Beats Fixed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| long_run | calm | HORIZON-MCF | Fixed-H5 | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] | 1 | 0.0% | PASS | NO |
| long_run | drift | HORIZON-MCF | Fixed-H5 | 1.0000 | 1.0000 | +0.0000 | [-0.0000, +0.0001] | 1 | 20.0% | PASS | NO |
| long_run | shock_impact | HORIZON-MCF | Fixed-H5 | 0.9959 | 0.9964 | -0.0005 | [-0.0015, +0.0006] | 0.3125 | 40.0% | PASS | NO |
| long_run | recovery | HORIZON-MCF | Fixed-H4 | 1.0000 | 0.9999 | +0.0000 | [-0.0000, +0.0001] | 0.625 | 40.0% | PASS | NO |
| long_run | opposite_drift | HORIZON-MCF | Fixed-H5 | 1.0000 | 1.0000 | -0.0000 | [-0.0000, +0.0000] | 1 | 0.0% | PASS | NO |
| long_run | second_shock_impact | HORIZON-MCF | Fixed-H5 | 0.9956 | 0.9961 | -0.0005 | [-0.0010, +0.0000] | 0.125 | 0.0% | PASS | NO |
| long_run | second_recovery | HORIZON-MCF | Fixed-H5 | 1.0000 | 1.0000 | +0.0000 | [-0.0000, +0.0000] | 1 | 20.0% | PASS | NO |
