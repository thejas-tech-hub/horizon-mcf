# Benchmark Summary (`split=validation`, `n_seeds=10`, `git=52d3ff1`)

All intervals are **means ± exact Student-t 95% CIs** (`t.ppf(0.975, df=n-1) * s / sqrt(n)`).
*Right-censored: mean ± Student-t 95% CI is conditional on recovered episodes only, alongside `% rec`.*

| Scenario | Controller | Fulfilment | Recovery Steps (among recovered) | Jain's Index | False Alarm | Detection Delay | ACI Cov. | Queue Slope | p95 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stable | ProportionalGreedy | 0.9982 ± 0.0009 | N/A | 0.9194 ± 0.0027 | N/A | N/A | N/A | 0.0074 ± 0.0153 | 0.21 ± 0.03 |
| stable | ProportionalMCF | 0.9981 ± 0.0008 | N/A | 0.8774 ± 0.0046 | N/A | N/A | N/A | 0.0133 ± 0.0114 | 0.37 ± 0.02 |
| stable | MaxMinFairShare | 0.9997 ± 0.0003 | N/A | 0.9737 ± 0.0030 | N/A | N/A | N/A | 0.0056 ± 0.0076 | 0.24 ± 0.02 |
| stable | HORIZON-MCF | 0.9998 ± 0.0001 | N/A | 0.9748 ± 0.0030 | 0.0038 ± 0.0040 | N/A | 0.9008 ± 0.0014 | -0.0274 ± 0.0055 | 2.82 ± 0.16 |
| stable | Fixed-H0 | 0.9987 ± 0.0004 | N/A | 0.8902 ± 0.0093 | N/A | N/A | 0.8994 ± 0.0014 | 0.0075 ± 0.0071 | 2.75 ± 0.50 |
| stable | Fixed-H1 | 0.9992 ± 0.0004 | N/A | 0.9111 ± 0.0087 | N/A | N/A | 0.9008 ± 0.0011 | -0.0049 ± 0.0051 | 2.36 ± 0.59 |
| stable | Fixed-H2 | 0.9992 ± 0.0004 | N/A | 0.9366 ± 0.0072 | N/A | N/A | 0.9010 ± 0.0014 | -0.0143 ± 0.0055 | 1.88 ± 0.39 |
| stable | Fixed-H3 | 0.9996 ± 0.0002 | N/A | 0.9549 ± 0.0062 | N/A | N/A | 0.9010 ± 0.0014 | -0.0207 ± 0.0065 | 5.15 ± 2.81 |
| stable | Fixed-H4 | 0.9997 ± 0.0002 | N/A | 0.9678 ± 0.0048 | N/A | N/A | 0.9010 ± 0.0014 | -0.0247 ± 0.0058 | 1.72 ± 0.26 |
| stable | Fixed-H5 | 0.9998 ± 0.0001 | N/A | 0.9753 ± 0.0034 | N/A | N/A | 0.9010 ± 0.0014 | -0.0263 ± 0.0057 | 1.55 ± 0.11 |
| stable | FastRLS | 0.9998 ± 0.0002 | N/A | 0.9837 ± 0.0019 | 0.0000 ± 0.0000 | N/A | 0.9009 ± 0.0009 | -0.0205 ± 0.0049 | 1.30 ± 0.14 |
| stable | CUSUMReset | 0.9998 ± 0.0001 | N/A | 0.9753 ± 0.0034 | 0.0000 ± 0.0000 | N/A | 0.9010 ± 0.0014 | -0.0263 ± 0.0057 | 1.42 ± 0.05 |
| stable | ClairvoyantOracle | 0.9998 ± 0.0001 | N/A | 0.9943 ± 0.0007 | 0.0000 ± 0.0000 | N/A | N/A | 0.0002 ± 0.0009 | 0.32 ± 0.03 |
| drift | ProportionalGreedy | 0.9982 ± 0.0006 | N/A | 0.9184 ± 0.0030 | N/A | N/A | N/A | 0.0121 ± 0.0094 | 0.14 ± 0.04 |
| drift | ProportionalMCF | 0.9986 ± 0.0009 | N/A | 0.8754 ± 0.0064 | N/A | N/A | N/A | 0.0029 ± 0.0090 | 0.30 ± 0.07 |
| drift | MaxMinFairShare | 0.9993 ± 0.0005 | N/A | 0.9698 ± 0.0052 | N/A | N/A | N/A | 0.0034 ± 0.0056 | 0.68 ± 0.20 |
| drift | HORIZON-MCF | 0.9997 ± 0.0002 | N/A | 0.9773 ± 0.0024 | 0.0030 ± 0.0032 | N/A | 0.8998 ± 0.0007 | -0.0184 ± 0.0032 | 2.47 ± 1.65 |
| drift | Fixed-H0 | 0.9986 ± 0.0008 | N/A | 0.8874 ± 0.0092 | N/A | N/A | 0.9000 ± 0.0006 | 0.0032 ± 0.0038 | 1.80 ± 0.22 |
| drift | Fixed-H1 | 0.9990 ± 0.0005 | N/A | 0.9097 ± 0.0078 | N/A | N/A | 0.9004 ± 0.0005 | -0.0042 ± 0.0036 | 4.30 ± 2.58 |
| drift | Fixed-H2 | 0.9993 ± 0.0004 | N/A | 0.9339 ± 0.0073 | N/A | N/A | 0.8998 ± 0.0008 | -0.0111 ± 0.0037 | 4.32 ± 2.57 |
| drift | Fixed-H3 | 0.9995 ± 0.0003 | N/A | 0.9566 ± 0.0050 | N/A | N/A | 0.8998 ± 0.0008 | -0.0152 ± 0.0040 | 3.71 ± 2.26 |
| drift | Fixed-H4 | 0.9997 ± 0.0002 | N/A | 0.9703 ± 0.0036 | N/A | N/A | 0.8998 ± 0.0008 | -0.0175 ± 0.0036 | 2.56 ± 1.62 |
| drift | Fixed-H5 | 0.9997 ± 0.0002 | N/A | 0.9778 ± 0.0024 | N/A | N/A | 0.8998 ± 0.0008 | -0.0177 ± 0.0034 | 2.94 ± 1.74 |
| drift | FastRLS | 0.9997 ± 0.0002 | N/A | 0.9851 ± 0.0017 | 0.0000 ± 0.0000 | N/A | 0.8991 ± 0.0006 | -0.0127 ± 0.0028 | 1.57 ± 0.15 |
| drift | CUSUMReset | 0.9998 ± 0.0002 | N/A | 0.9777 ± 0.0025 | 0.0002 ± 0.0004 | N/A | 0.8999 ± 0.0008 | -0.0176 ± 0.0034 | 2.28 ± 0.70 |
| drift | ClairvoyantOracle | 0.9997 ± 0.0002 | N/A | 0.9933 ± 0.0007 | 0.0000 ± 0.0000 | N/A | N/A | 0.0006 ± 0.0008 | 0.44 ± 0.10 |
| shock | ProportionalGreedy | 0.9942 ± 0.0014 | 73.2 ± 85.2 (50% rec) | 0.9413 ± 0.0024 | N/A | N/A | N/A | 0.1905 ± 0.0412 | 0.17 ± 0.04 |
| shock | ProportionalMCF | 0.9960 ± 0.0008 | 69.1 ± 46.6 (70% rec) | 0.9064 ± 0.0058 | N/A | N/A | N/A | 0.1350 ± 0.0256 | 0.37 ± 0.08 |
| shock | MaxMinFairShare | 0.9969 ± 0.0003 | N/A (0% rec) | 0.9466 ± 0.0024 | N/A | N/A | N/A | 0.1387 ± 0.0203 | 0.27 ± 0.08 |
| shock | HORIZON-MCF | 0.9992 ± 0.0002 | 119.4 ± 57.4 (90% rec) | 0.9532 ± 0.0042 | 0.0039 ± 0.0043 | 0.8 ± 0.3 | 0.8992 ± 0.0006 | 0.0180 ± 0.0044 | 2.22 ± 0.42 |
| shock | Fixed-H0 | 0.9945 ± 0.0014 | N/A (0% rec) | 0.9091 ± 0.0049 | N/A | N/A | 0.8991 ± 0.0008 | 0.2603 ± 0.0546 | 2.90 ± 0.70 |
| shock | Fixed-H1 | 0.9966 ± 0.0009 | 219.5 ± 120.7 (20% rec) | 0.9090 ± 0.0037 | N/A | N/A | 0.8992 ± 0.0007 | 0.1444 ± 0.0419 | 2.17 ± 0.45 |
| shock | Fixed-H2 | 0.9980 ± 0.0004 | 74.9 ± 37.4 (80% rec) | 0.9183 ± 0.0050 | N/A | N/A | 0.8992 ± 0.0006 | 0.0699 ± 0.0258 | 1.94 ± 0.43 |
| shock | Fixed-H3 | 0.9987 ± 0.0003 | 62.3 ± 32.2 (90% rec) | 0.9346 ± 0.0047 | N/A | N/A | 0.8992 ± 0.0006 | 0.0374 ± 0.0153 | 1.97 ± 0.39 |
| shock | Fixed-H4 | 0.9991 ± 0.0002 | 90.1 ± 57.4 (100% rec) | 0.9476 ± 0.0047 | N/A | N/A | 0.8992 ± 0.0006 | 0.0245 ± 0.0085 | 1.98 ± 0.37 |
| shock | Fixed-H5 | 0.9992 ± 0.0002 | 111.4 ± 61.1 (90% rec) | 0.9544 ± 0.0038 | N/A | N/A | 0.8992 ± 0.0006 | 0.0189 ± 0.0055 | 1.86 ± 0.26 |
| shock | FastRLS | 0.9992 ± 0.0002 | 140.5 ± 59.2 (80% rec) | 0.9580 ± 0.0035 | 0.0000 ± 0.0000 | N/A | 0.8988 ± 0.0006 | 0.0235 ± 0.0059 | 1.40 ± 0.16 |
| shock | CUSUMReset | 0.9991 ± 0.0002 | 124.5 ± 50.7 (80% rec) | 0.9507 ± 0.0056 | 0.0012 ± 0.0015 | 0.4 ± 0.4 | 0.8993 ± 0.0005 | 0.0239 ± 0.0109 | 1.65 ± 0.18 |
| shock | ClairvoyantOracle | 0.9993 ± 0.0002 | 102.0 ± 58.8 (80% rec) | 0.9754 ± 0.0019 | 0.0000 ± 0.0000 | N/A | N/A | 0.0286 ± 0.0055 | 0.38 ± 0.10 |
| shock_in_drift | ProportionalGreedy | 0.9991 ± 0.0004 | 71.0 ± 3.7 (100% rec) | 0.9245 ± 0.0018 | N/A | N/A | N/A | 0.0052 ± 0.0028 | 0.11 ± 0.03 |
| shock_in_drift | ProportionalMCF | 0.9992 ± 0.0003 | 67.5 ± 20.0 (100% rec) | 0.8793 ± 0.0077 | N/A | N/A | N/A | 0.0043 ± 0.0013 | 0.22 ± 0.02 |
| shock_in_drift | MaxMinFairShare | 0.9997 ± 0.0002 | 79.8 ± 12.3 (100% rec) | 0.9623 ± 0.0059 | N/A | N/A | N/A | 0.0033 ± 0.0011 | 0.13 ± 0.02 |
| shock_in_drift | HORIZON-MCF | 1.0000 ± 0.0000 | 70.4 ± 4.4 (100% rec) | 0.9796 ± 0.0017 | 0.0023 ± 0.0024 | 0.3 ± 0.3 | 0.8994 ± 0.0004 | -0.0038 ± 0.0006 | 1.57 ± 0.06 |
| shock_in_drift | Fixed-H0 | 0.9993 ± 0.0003 | 82.1 ± 5.0 (100% rec) | 0.8750 ± 0.0073 | N/A | N/A | 0.8997 ± 0.0004 | 0.0067 ± 0.0012 | 1.61 ± 0.07 |
| shock_in_drift | Fixed-H1 | 0.9996 ± 0.0002 | 76.6 ± 5.0 (100% rec) | 0.9009 ± 0.0075 | N/A | N/A | 0.8996 ± 0.0005 | 0.0018 ± 0.0010 | 1.53 ± 0.06 |
| shock_in_drift | Fixed-H2 | 0.9998 ± 0.0001 | 71.3 ± 4.3 (100% rec) | 0.9317 ± 0.0060 | N/A | N/A | 0.8993 ± 0.0004 | -0.0017 ± 0.0010 | 1.82 ± 0.26 |
| shock_in_drift | Fixed-H3 | 0.9999 ± 0.0001 | 68.9 ± 4.2 (100% rec) | 0.9570 ± 0.0041 | N/A | N/A | 0.8993 ± 0.0004 | -0.0033 ± 0.0009 | 1.54 ± 0.05 |
| shock_in_drift | Fixed-H4 | 0.9999 ± 0.0001 | 67.5 ± 7.5 (100% rec) | 0.9727 ± 0.0026 | N/A | N/A | 0.8993 ± 0.0004 | -0.0041 ± 0.0009 | 1.96 ± 0.35 |
| shock_in_drift | Fixed-H5 | 0.9999 ± 0.0000 | 68.8 ± 8.0 (100% rec) | 0.9801 ± 0.0017 | N/A | N/A | 0.8993 ± 0.0004 | -0.0040 ± 0.0008 | 1.83 ± 0.31 |
| shock_in_drift | FastRLS | 0.9999 ± 0.0000 | 72.7 ± 4.9 (100% rec) | 0.9838 ± 0.0014 | 0.0000 ± 0.0000 | N/A | 0.8992 ± 0.0005 | -0.0021 ± 0.0006 | 1.27 ± 0.04 |
| shock_in_drift | CUSUMReset | 0.9999 ± 0.0000 | 71.9 ± 4.2 (100% rec) | 0.9724 ± 0.0029 | 0.0028 ± 0.0023 | 0.2 ± 0.3 | 0.8995 ± 0.0005 | -0.0014 ± 0.0008 | 1.50 ± 0.08 |
| shock_in_drift | ClairvoyantOracle | 0.9999 ± 0.0001 | 60.2 ± 11.1 (100% rec) | 0.9889 ± 0.0009 | 0.0000 ± 0.0000 | N/A | N/A | 0.0007 ± 0.0002 | 0.33 ± 0.03 |
| false_alarm | ProportionalGreedy | 0.9980 ± 0.0009 | 10.1 ± 6.3 (100% rec) | 0.9201 ± 0.0023 | N/A | N/A | N/A | 0.0095 ± 0.0149 | 0.13 ± 0.03 |
| false_alarm | ProportionalMCF | 0.9985 ± 0.0005 | 5.1 ± 2.8 (100% rec) | 0.8777 ± 0.0047 | N/A | N/A | N/A | 0.0074 ± 0.0152 | 0.28 ± 0.05 |
| false_alarm | MaxMinFairShare | 0.9997 ± 0.0002 | 12.0 ± 4.9 (100% rec) | 0.9718 ± 0.0032 | N/A | N/A | N/A | 0.0015 ± 0.0059 | 0.16 ± 0.03 |
| false_alarm | HORIZON-MCF | 0.9999 ± 0.0002 | 6.8 ± 2.9 (100% rec) | 0.9737 ± 0.0027 | 0.0125 ± 0.0151 | 16.7 ± 42.8 | 0.9006 ± 0.0013 | -0.0277 ± 0.0056 | 1.66 ± 0.33 |
| false_alarm | Fixed-H0 | 0.9989 ± 0.0004 | 7.4 ± 3.7 (100% rec) | 0.8907 ± 0.0089 | N/A | N/A | 0.8997 ± 0.0010 | 0.0055 ± 0.0075 | 2.01 ± 0.60 |
| false_alarm | Fixed-H1 | 0.9992 ± 0.0003 | 8.3 ± 3.4 (100% rec) | 0.9121 ± 0.0082 | N/A | N/A | 0.9008 ± 0.0011 | -0.0073 ± 0.0058 | 3.32 ± 0.85 |
| false_alarm | Fixed-H2 | 0.9993 ± 0.0003 | 10.6 ± 3.9 (100% rec) | 0.9351 ± 0.0071 | N/A | N/A | 0.9007 ± 0.0013 | -0.0154 ± 0.0057 | 2.54 ± 0.65 |
| false_alarm | Fixed-H3 | 0.9996 ± 0.0002 | 6.7 ± 3.3 (100% rec) | 0.9545 ± 0.0063 | N/A | N/A | 0.9007 ± 0.0013 | -0.0214 ± 0.0059 | 1.83 ± 0.35 |
| false_alarm | Fixed-H4 | 0.9997 ± 0.0002 | 5.1 ± 2.6 (100% rec) | 0.9677 ± 0.0044 | N/A | N/A | 0.9007 ± 0.0013 | -0.0252 ± 0.0061 | 2.04 ± 0.34 |
| false_alarm | Fixed-H5 | 0.9999 ± 0.0002 | 6.6 ± 3.2 (100% rec) | 0.9749 ± 0.0031 | N/A | N/A | 0.9007 ± 0.0013 | -0.0265 ± 0.0057 | 1.68 ± 0.21 |
| false_alarm | FastRLS | 0.9999 ± 0.0002 | 9.5 ± 5.9 (100% rec) | 0.9828 ± 0.0019 | 0.0000 ± 0.0000 | N/A | 0.9002 ± 0.0010 | -0.0211 ± 0.0048 | 1.54 ± 0.48 |
| false_alarm | CUSUMReset | 0.9998 ± 0.0002 | 10.0 ± 4.0 (100% rec) | 0.9699 ± 0.0047 | 0.0000 ± 0.0000 | 12.5 ± 29.6 | 0.9007 ± 0.0013 | -0.0240 ± 0.0059 | 1.69 ± 0.22 |
| false_alarm | ClairvoyantOracle | 0.9998 ± 0.0001 | 5.2 ± 3.0 (100% rec) | 0.9939 ± 0.0009 | 0.0000 ± 0.0000 | N/A | N/A | 0.0002 ± 0.0009 | 0.39 ± 0.08 |

## Oracle Capture Ratios

*ClairvoyantOracle is an unbuffered expected-rate stochastic reference (using true Poisson means without ACI); values greater than 1.0 occur when ACI-buffered planners serve slightly more realized orders on finite samples.*

| Scenario | Controller | Fulfilment | oracle_capture_vs_greedy | oracle_capture_vs_propmcf |
|---|---|---:|---:|---:|
| stable | ProportionalGreedy | 0.9982 | 0.0000 | 0.0673 |
| stable | ProportionalMCF | 0.9981 | -0.0721 | 0.0000 |
| stable | MaxMinFairShare | 0.9997 | 0.8909 | 0.8983 |
| stable | HORIZON-MCF | 0.9998 | 0.9999 | 0.9999 |
| stable | Fixed-H0 | 0.9987 | 0.3265 | 0.3718 |
| stable | Fixed-H1 | 0.9992 | 0.5884 | 0.6161 |
| stable | Fixed-H2 | 0.9992 | 0.6121 | 0.6382 |
| stable | Fixed-H3 | 0.9996 | 0.8363 | 0.8473 |
| stable | Fixed-H4 | 0.9997 | 0.9090 | 0.9151 |
| stable | Fixed-H5 | 0.9998 | 0.9999 | 0.9999 |
| stable | FastRLS | 0.9998 | 0.9998 | 0.9998 |
| stable | CUSUMReset | 0.9998 | 0.9999 | 0.9999 |
| stable | ClairvoyantOracle | 0.9998 | 1.0000 | 1.0000 |
| drift | ProportionalGreedy | 0.9982 | 0.0000 | -0.3574 |
| drift | ProportionalMCF | 0.9986 | 0.2633 | 0.0000 |
| drift | MaxMinFairShare | 0.9993 | 0.7278 | 0.6305 |
| drift | HORIZON-MCF | 0.9997 | 1.0000 | 0.9999 |
| drift | Fixed-H0 | 0.9986 | 0.2425 | -0.0283 |
| drift | Fixed-H1 | 0.9990 | 0.4900 | 0.3077 |
| drift | Fixed-H2 | 0.9993 | 0.6930 | 0.5833 |
| drift | Fixed-H3 | 0.9995 | 0.8466 | 0.7918 |
| drift | Fixed-H4 | 0.9997 | 0.9900 | 0.9865 |
| drift | Fixed-H5 | 0.9997 | 1.0000 | 0.9999 |
| drift | FastRLS | 0.9997 | 0.9999 | 0.9998 |
| drift | CUSUMReset | 0.9998 | 1.0198 | 1.0268 |
| drift | ClairvoyantOracle | 0.9997 | 1.0000 | 1.0000 |
| shock | ProportionalGreedy | 0.9942 | 0.0000 | -0.5527 |
| shock | ProportionalMCF | 0.9960 | 0.3559 | 0.0000 |
| shock | MaxMinFairShare | 0.9969 | 0.5236 | 0.2603 |
| shock | HORIZON-MCF | 0.9992 | 0.9775 | 0.9651 |
| shock | Fixed-H0 | 0.9945 | 0.0651 | -0.4516 |
| shock | Fixed-H1 | 0.9966 | 0.4729 | 0.1815 |
| shock | Fixed-H2 | 0.9980 | 0.7364 | 0.5907 |
| shock | Fixed-H3 | 0.9987 | 0.8781 | 0.8107 |
| shock | Fixed-H4 | 0.9991 | 0.9551 | 0.9304 |
| shock | Fixed-H5 | 0.9992 | 0.9738 | 0.9593 |
| shock | FastRLS | 0.9992 | 0.9776 | 0.9652 |
| shock | CUSUMReset | 0.9991 | 0.9652 | 0.9459 |
| shock | ClairvoyantOracle | 0.9993 | 1.0000 | 1.0000 |
| shock_in_drift | ProportionalGreedy | 0.9991 | 0.0000 | -0.1055 |
| shock_in_drift | ProportionalMCF | 0.9992 | 0.0955 | 0.0000 |
| shock_in_drift | MaxMinFairShare | 0.9997 | 0.7036 | 0.6723 |
| shock_in_drift | HORIZON-MCF | 1.0000 | 1.0222 | 1.0245 |
| shock_in_drift | Fixed-H0 | 0.9993 | 0.2256 | 0.1439 |
| shock_in_drift | Fixed-H1 | 0.9996 | 0.5481 | 0.5004 |
| shock_in_drift | Fixed-H2 | 0.9998 | 0.8146 | 0.7950 |
| shock_in_drift | Fixed-H3 | 0.9999 | 0.9221 | 0.9139 |
| shock_in_drift | Fixed-H4 | 0.9999 | 0.9926 | 0.9918 |
| shock_in_drift | Fixed-H5 | 0.9999 | 1.0148 | 1.0164 |
| shock_in_drift | FastRLS | 0.9999 | 1.0185 | 1.0205 |
| shock_in_drift | CUSUMReset | 0.9999 | 1.0074 | 1.0082 |
| shock_in_drift | ClairvoyantOracle | 0.9999 | 1.0000 | 1.0000 |
| false_alarm | ProportionalGreedy | 0.9980 | 0.0000 | -0.3688 |
| false_alarm | ProportionalMCF | 0.9985 | 0.2695 | 0.0000 |
| false_alarm | MaxMinFairShare | 0.9997 | 0.9052 | 0.8703 |
| false_alarm | HORIZON-MCF | 0.9999 | 1.0055 | 1.0075 |
| false_alarm | Fixed-H0 | 0.9989 | 0.4581 | 0.2583 |
| false_alarm | Fixed-H1 | 0.9992 | 0.6395 | 0.5066 |
| false_alarm | Fixed-H2 | 0.9993 | 0.7118 | 0.6055 |
| false_alarm | Fixed-H3 | 0.9996 | 0.8673 | 0.8183 |
| false_alarm | Fixed-H4 | 0.9997 | 0.9060 | 0.8713 |
| false_alarm | Fixed-H5 | 0.9999 | 1.0055 | 1.0075 |
| false_alarm | FastRLS | 0.9999 | 1.0054 | 1.0075 |
| false_alarm | CUSUMReset | 0.9998 | 0.9833 | 0.9772 |
| false_alarm | ClairvoyantOracle | 0.9998 | 1.0000 | 1.0000 |

## Central Claim: Phase-Level Non-Inferiority vs. Best Fixed-H

Best `Fixed-H` per phase was selected on this split.

| Scenario | Phase | Target | Best Fixed-H | Target Mean | Fixed Mean | Mean Diff | 95% Student-t CI | Wilcoxon p | Win Rate | Non-Inf (2pp) | Beats Fixed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| stable | calm | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | +0.0000 | [+0.0000, +0.0000] | 1 | 0.0% | PASS | NO |
| drift | drift | HORIZON-MCF | Fixed-H5 | 0.9997 | 0.9997 | +0.0000 | [+0.0000, +0.0000] | 1 | 0.0% | PASS | NO |
| shock | calm | HORIZON-MCF | Fixed-H5 | 0.9994 | 0.9993 | +0.0000 | [-0.0001, +0.0001] | 0.25 | 30.0% | PASS | NO |
| shock | shock_onset | HORIZON-MCF | Fixed-H5 | 0.9806 | 0.9801 | +0.0006 | [-0.0017, +0.0028] | 0.8125 | 40.0% | PASS | NO |
| shock | shock_impact | HORIZON-MCF | Fixed-H5 | 0.9942 | 0.9943 | -0.0001 | [-0.0009, +0.0007] | 0.9219 | 50.0% | PASS | NO |
| shock | persistent_stabilization | HORIZON-MCF | Fixed-H5 | 0.9985 | 0.9985 | +0.0000 | [-0.0001, +0.0002] | 1 | 50.0% | PASS | NO |
| shock_in_drift | calm | HORIZON-MCF | Fixed-H5 | 0.9981 | 0.9984 | -0.0003 | [-0.0006, +0.0000] | 0.1094 | 10.0% | PASS | NO |
| shock_in_drift | drift_pre | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | -0.0000 | [-0.0001, +0.0000] | 0.2969 | 20.0% | PASS | NO |
| shock_in_drift | shock_impact | HORIZON-MCF | Fixed-H5 | 0.9937 | 0.9943 | -0.0007 | [-0.0019, +0.0006] | 0.5566 | 40.0% | PASS | NO |
| shock_in_drift | recovery | HORIZON-MCF | Fixed-H5 | 0.9995 | 0.9995 | +0.0001 | [-0.0001, +0.0003] | 0.5703 | 50.0% | PASS | NO |
| shock_in_drift | drift_post | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | +0.0000 | [-0.0001, +0.0001] | 0.875 | 30.0% | PASS | NO |
| false_alarm | calm | HORIZON-MCF | Fixed-H5 | 0.9985 | 0.9987 | -0.0002 | [-0.0007, +0.0003] | 0.4375 | 30.0% | PASS | NO |
| false_alarm | outlier_1 | HORIZON-MCF | Fixed-H5 | 0.6227 | 0.6515 | -0.0288 | [-0.0591, +0.0015] | 0.05469 | 10.0% | FAIL | NO |
| false_alarm | between_outliers | HORIZON-MCF | Fixed-H5 | 0.9995 | 0.9995 | +0.0000 | [-0.0000, +0.0000] | 0.125 | 40.0% | PASS | NO |
| false_alarm | outlier_2 | HORIZON-MCF | Fixed-H5 | 0.7120 | 0.7452 | -0.0332 | [-0.0846, +0.0181] | 0.1562 | 20.0% | FAIL | NO |
| false_alarm | post_outliers | HORIZON-MCF | Fixed-H5 | 0.9995 | 0.9995 | +0.0000 | [-0.0000, +0.0000] | 1 | 10.0% | PASS | NO |
