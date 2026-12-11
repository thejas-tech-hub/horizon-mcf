# Benchmark Summary (`split=test`, `n_seeds=30`, `git=52d3ff1`)

All intervals are **means ± exact Student-t 95% CIs** (`t.ppf(0.975, df=n-1) * s / sqrt(n)`).
*Right-censored: mean ± Student-t 95% CI is conditional on recovered episodes only, alongside `% rec`.*

| Scenario | Controller | Fulfilment | Recovery Steps (among recovered) | Jain's Index | False Alarm | Detection Delay | ACI Cov. | Queue Slope | p95 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stable | ProportionalGreedy | 0.9978 ± 0.0005 | N/A | 0.9218 ± 0.0021 | N/A | N/A | N/A | 0.0083 ± 0.0072 | 0.49 ± 0.07 |
| stable | ProportionalMCF | 0.9983 ± 0.0004 | N/A | 0.8811 ± 0.0039 | N/A | N/A | N/A | 0.0057 ± 0.0061 | 1.30 ± 0.23 |
| stable | MaxMinFairShare | 0.9997 ± 0.0001 | N/A | 0.9667 ± 0.0043 | N/A | N/A | N/A | 0.0034 ± 0.0038 | 0.82 ± 0.16 |
| stable | HORIZON-MCF | 0.9998 ± 0.0001 | N/A | 0.9730 ± 0.0017 | 0.0026 ± 0.0010 | N/A | 0.9022 ± 0.0020 | -0.0301 ± 0.0029 | 10.47 ± 0.76 |
| stable | Fixed-H0 | 0.9984 ± 0.0004 | N/A | 0.8902 ± 0.0046 | N/A | N/A | 0.9006 ± 0.0020 | 0.0042 ± 0.0054 | 9.52 ± 0.59 |
| stable | Fixed-H1 | 0.9989 ± 0.0003 | N/A | 0.9115 ± 0.0040 | N/A | N/A | 0.9021 ± 0.0019 | -0.0066 ± 0.0040 | 8.81 ± 2.06 |
| stable | Fixed-H2 | 0.9992 ± 0.0003 | N/A | 0.9340 ± 0.0036 | N/A | N/A | 0.9022 ± 0.0020 | -0.0159 ± 0.0029 | 4.93 ± 0.70 |
| stable | Fixed-H3 | 0.9995 ± 0.0002 | N/A | 0.9528 ± 0.0028 | N/A | N/A | 0.9022 ± 0.0020 | -0.0235 ± 0.0030 | 4.32 ± 0.28 |
| stable | Fixed-H4 | 0.9997 ± 0.0001 | N/A | 0.9659 ± 0.0021 | N/A | N/A | 0.9022 ± 0.0020 | -0.0278 ± 0.0028 | 4.31 ± 0.25 |
| stable | Fixed-H5 | 0.9998 ± 0.0001 | N/A | 0.9737 ± 0.0016 | N/A | N/A | 0.9022 ± 0.0020 | -0.0298 ± 0.0027 | 3.72 ± 0.28 |
| stable | FastRLS | 0.9998 ± 0.0001 | N/A | 0.9822 ± 0.0010 | 0.0000 ± 0.0000 | N/A | 0.9016 ± 0.0019 | -0.0226 ± 0.0024 | 3.26 ± 0.26 |
| stable | CUSUMReset | 0.9998 ± 0.0001 | N/A | 0.9729 ± 0.0018 | 0.0014 ± 0.0008 | N/A | 0.9022 ± 0.0020 | -0.0291 ± 0.0027 | 3.77 ± 0.31 |
| stable | ClairvoyantOracle | 0.9998 ± 0.0001 | N/A | 0.9936 ± 0.0004 | 0.0000 ± 0.0000 | N/A | N/A | 0.0001 ± 0.0008 | 0.86 ± 0.08 |
| drift | ProportionalGreedy | 0.9983 ± 0.0004 | N/A | 0.9195 ± 0.0016 | N/A | N/A | N/A | 0.0020 ± 0.0050 | 0.27 ± 0.03 |
| drift | ProportionalMCF | 0.9987 ± 0.0003 | N/A | 0.8774 ± 0.0039 | N/A | N/A | N/A | 0.0011 ± 0.0040 | 0.45 ± 0.07 |
| drift | MaxMinFairShare | 0.9995 ± 0.0002 | N/A | 0.9666 ± 0.0044 | N/A | N/A | N/A | 0.0011 ± 0.0026 | 0.23 ± 0.03 |
| drift | HORIZON-MCF | 0.9998 ± 0.0001 | N/A | 0.9769 ± 0.0015 | 0.0025 ± 0.0010 | N/A | 0.9014 ± 0.0019 | -0.0195 ± 0.0018 | 3.83 ± 0.29 |
| drift | Fixed-H0 | 0.9990 ± 0.0002 | N/A | 0.8885 ± 0.0054 | N/A | N/A | 0.9012 ± 0.0019 | -0.0006 ± 0.0024 | 3.75 ± 0.29 |
| drift | Fixed-H1 | 0.9993 ± 0.0002 | N/A | 0.9104 ± 0.0052 | N/A | N/A | 0.9017 ± 0.0019 | -0.0067 ± 0.0020 | 4.27 ± 0.17 |
| drift | Fixed-H2 | 0.9995 ± 0.0002 | N/A | 0.9348 ± 0.0044 | N/A | N/A | 0.9014 ± 0.0019 | -0.0126 ± 0.0015 | 4.19 ± 0.19 |
| drift | Fixed-H3 | 0.9997 ± 0.0001 | N/A | 0.9556 ± 0.0033 | N/A | N/A | 0.9014 ± 0.0019 | -0.0164 ± 0.0016 | 3.65 ± 0.34 |
| drift | Fixed-H4 | 0.9998 ± 0.0001 | N/A | 0.9696 ± 0.0022 | N/A | N/A | 0.9014 ± 0.0019 | -0.0187 ± 0.0016 | 4.20 ± 1.17 |
| drift | Fixed-H5 | 0.9998 ± 0.0001 | N/A | 0.9773 ± 0.0014 | N/A | N/A | 0.9014 ± 0.0019 | -0.0193 ± 0.0019 | 11.37 ± 0.77 |
| drift | FastRLS | 0.9998 ± 0.0001 | N/A | 0.9845 ± 0.0008 | 0.0000 ± 0.0000 | N/A | 0.9011 ± 0.0019 | -0.0136 ± 0.0013 | 8.08 ± 0.50 |
| drift | CUSUMReset | 0.9997 ± 0.0002 | N/A | 0.9761 ± 0.0017 | 0.0014 ± 0.0007 | N/A | 0.9011 ± 0.0019 | -0.0181 ± 0.0017 | 7.69 ± 0.28 |
| drift | ClairvoyantOracle | 0.9998 ± 0.0001 | N/A | 0.9928 ± 0.0006 | 0.0000 ± 0.0000 | N/A | N/A | 0.0002 ± 0.0006 | 1.77 ± 0.39 |
| shock | ProportionalGreedy | 0.9951 ± 0.0006 | 109.6 ± 27.0 (27% rec) | 0.9434 ± 0.0012 | N/A | N/A | N/A | 0.1938 ± 0.0160 | 0.37 ± 0.03 |
| shock | ProportionalMCF | 0.9965 ± 0.0006 | 94.6 ± 31.3 (73% rec) | 0.9125 ± 0.0032 | N/A | N/A | N/A | 0.1354 ± 0.0136 | 0.99 ± 0.16 |
| shock | MaxMinFairShare | 0.9970 ± 0.0005 | 162.0 ± N/A (3% rec) | 0.9473 ± 0.0017 | N/A | N/A | N/A | 0.1433 ± 0.0094 | 0.48 ± 0.09 |
| shock | HORIZON-MCF | 0.9992 ± 0.0002 | 79.4 ± 23.2 (70% rec) | 0.9518 ± 0.0019 | 0.0064 ± 0.0037 | 0.7 ± 0.2 | 0.9006 ± 0.0020 | 0.0173 ± 0.0022 | 7.20 ± 0.34 |
| shock | Fixed-H0 | 0.9940 ± 0.0007 | 130.0 ± 280.9 (10% rec) | 0.9118 ± 0.0025 | N/A | N/A | 0.9007 ± 0.0018 | 0.2674 ± 0.0336 | 7.31 ± 0.34 |
| shock | Fixed-H1 | 0.9964 ± 0.0006 | 115.2 ± 46.3 (43% rec) | 0.9130 ± 0.0025 | N/A | N/A | 0.9008 ± 0.0020 | 0.1420 ± 0.0234 | 6.75 ± 0.38 |
| shock | Fixed-H2 | 0.9980 ± 0.0004 | 110.4 ± 25.9 (90% rec) | 0.9201 ± 0.0022 | N/A | N/A | 0.9006 ± 0.0020 | 0.0669 ± 0.0099 | 7.49 ± 0.65 |
| shock | Fixed-H3 | 0.9987 ± 0.0003 | 92.1 ± 23.4 (90% rec) | 0.9338 ± 0.0023 | N/A | N/A | 0.9006 ± 0.0020 | 0.0361 ± 0.0051 | 7.14 ± 1.33 |
| shock | Fixed-H4 | 0.9991 ± 0.0002 | 77.1 ± 19.9 (80% rec) | 0.9454 ± 0.0019 | N/A | N/A | 0.9006 ± 0.0020 | 0.0228 ± 0.0031 | 7.83 ± 0.46 |
| shock | Fixed-H5 | 0.9992 ± 0.0002 | 91.3 ± 27.1 (63% rec) | 0.9527 ± 0.0019 | N/A | N/A | 0.9006 ± 0.0020 | 0.0178 ± 0.0023 | 1.72 ± 0.11 |
| shock | FastRLS | 0.9992 ± 0.0002 | 133.0 ± 33.7 (60% rec) | 0.9577 ± 0.0016 | 0.0000 ± 0.0000 | N/A | 0.9001 ± 0.0020 | 0.0223 ± 0.0024 | 1.33 ± 0.06 |
| shock | CUSUMReset | 0.9991 ± 0.0003 | 122.8 ± 35.6 (57% rec) | 0.9479 ± 0.0023 | 0.0012 ± 0.0013 | 0.3 ± 0.2 | 0.9008 ± 0.0020 | 0.0234 ± 0.0040 | 1.55 ± 0.13 |
| shock | ClairvoyantOracle | 0.9994 ± 0.0002 | 70.9 ± 29.1 (77% rec) | 0.9740 ± 0.0012 | 0.0000 ± 0.0000 | N/A | N/A | 0.0289 ± 0.0021 | 0.32 ± 0.02 |
| shock_in_drift | ProportionalGreedy | 0.9990 ± 0.0002 | 69.2 ± 5.5 (100% rec) | 0.9254 ± 0.0019 | N/A | N/A | N/A | 0.0029 ± 0.0015 | 0.09 ± 0.00 |
| shock_in_drift | ProportionalMCF | 0.9992 ± 0.0002 | 67.1 ± 6.5 (100% rec) | 0.8818 ± 0.0037 | N/A | N/A | N/A | 0.0021 ± 0.0011 | 0.21 ± 0.02 |
| shock_in_drift | MaxMinFairShare | 0.9998 ± 0.0001 | 77.6 ± 5.1 (100% rec) | 0.9570 ± 0.0044 | N/A | N/A | N/A | 0.0013 ± 0.0009 | 0.12 ± 0.01 |
| shock_in_drift | HORIZON-MCF | 0.9999 ± 0.0000 | 69.9 ± 2.2 (100% rec) | 0.9791 ± 0.0009 | 0.0017 ± 0.0007 | 0.6 ± 0.2 | 0.9009 ± 0.0019 | -0.0047 ± 0.0004 | 1.59 ± 0.06 |
| shock_in_drift | Fixed-H0 | 0.9994 ± 0.0001 | 80.3 ± 6.4 (100% rec) | 0.8757 ± 0.0036 | N/A | N/A | 0.9010 ± 0.0019 | 0.0039 ± 0.0009 | 1.53 ± 0.03 |
| shock_in_drift | Fixed-H1 | 0.9996 ± 0.0001 | 77.1 ± 4.9 (100% rec) | 0.9015 ± 0.0037 | N/A | N/A | 0.9010 ± 0.0019 | -0.0001 ± 0.0007 | 1.54 ± 0.04 |
| shock_in_drift | Fixed-H2 | 0.9997 ± 0.0001 | 70.9 ± 2.2 (100% rec) | 0.9313 ± 0.0032 | N/A | N/A | 0.9009 ± 0.0019 | -0.0027 ± 0.0005 | 1.61 ± 0.05 |
| shock_in_drift | Fixed-H3 | 0.9998 ± 0.0000 | 66.1 ± 3.3 (100% rec) | 0.9562 ± 0.0023 | N/A | N/A | 0.9009 ± 0.0019 | -0.0044 ± 0.0004 | 1.53 ± 0.02 |
| shock_in_drift | Fixed-H4 | 0.9999 ± 0.0000 | 68.6 ± 4.2 (100% rec) | 0.9720 ± 0.0014 | N/A | N/A | 0.9009 ± 0.0019 | -0.0048 ± 0.0004 | 2.64 ± 0.90 |
| shock_in_drift | Fixed-H5 | 0.9999 ± 0.0000 | 68.4 ± 2.9 (100% rec) | 0.9798 ± 0.0009 | N/A | N/A | 0.9009 ± 0.0019 | -0.0046 ± 0.0004 | 7.69 ± 0.15 |
| shock_in_drift | FastRLS | 0.9999 ± 0.0000 | 67.7 ± 3.0 (100% rec) | 0.9838 ± 0.0007 | 0.0000 ± 0.0000 | N/A | 0.9008 ± 0.0019 | -0.0024 ± 0.0003 | 2.03 ± 0.62 |
| shock_in_drift | CUSUMReset | 0.9999 ± 0.0000 | 73.7 ± 3.6 (100% rec) | 0.9720 ± 0.0015 | 0.0025 ± 0.0010 | 0.1 ± 0.1 | 0.9010 ± 0.0019 | -0.0022 ± 0.0006 | 6.49 ± 0.98 |
| shock_in_drift | ClairvoyantOracle | 0.9999 ± 0.0000 | 58.9 ± 7.5 (100% rec) | 0.9889 ± 0.0006 | 0.0000 ± 0.0000 | N/A | N/A | 0.0004 ± 0.0001 | 1.41 ± 0.05 |
| false_alarm | ProportionalGreedy | 0.9980 ± 0.0005 | 11.3 ± 3.3 (100% rec) | 0.9232 ± 0.0019 | N/A | N/A | N/A | 0.0059 ± 0.0066 | 0.46 ± 0.02 |
| false_alarm | ProportionalMCF | 0.9981 ± 0.0004 | 13.8 ± 8.7 (100% rec) | 0.8809 ± 0.0040 | N/A | N/A | N/A | 0.0056 ± 0.0065 | 0.87 ± 0.06 |
| false_alarm | MaxMinFairShare | 0.9997 ± 0.0001 | 14.6 ± 4.2 (100% rec) | 0.9641 ± 0.0046 | N/A | N/A | N/A | 0.0044 ± 0.0046 | 0.34 ± 0.05 |
| false_alarm | HORIZON-MCF | 0.9998 ± 0.0001 | 7.5 ± 2.3 (100% rec) | 0.9714 ± 0.0018 | 0.0080 ± 0.0035 | 19.5 ± 21.3 | 0.9019 ± 0.0019 | -0.0300 ± 0.0030 | 11.78 ± 2.98 |
| false_alarm | Fixed-H0 | 0.9985 ± 0.0004 | 10.2 ± 4.0 (100% rec) | 0.8900 ± 0.0042 | N/A | N/A | 0.9007 ± 0.0021 | 0.0030 ± 0.0048 | 19.58 ± 2.23 |
| false_alarm | Fixed-H1 | 0.9989 ± 0.0003 | 9.6 ± 2.9 (100% rec) | 0.9102 ± 0.0039 | N/A | N/A | 0.9020 ± 0.0019 | -0.0075 ± 0.0034 | 16.64 ± 1.89 |
| false_alarm | Fixed-H2 | 0.9992 ± 0.0003 | 7.0 ± 1.8 (100% rec) | 0.9330 ± 0.0034 | N/A | N/A | 0.9019 ± 0.0019 | -0.0165 ± 0.0028 | 14.23 ± 0.71 |
| false_alarm | Fixed-H3 | 0.9995 ± 0.0002 | 7.0 ± 2.2 (100% rec) | 0.9517 ± 0.0026 | N/A | N/A | 0.9020 ± 0.0019 | -0.0238 ± 0.0028 | 13.17 ± 1.72 |
| false_alarm | Fixed-H4 | 0.9996 ± 0.0002 | 7.2 ± 2.4 (100% rec) | 0.9650 ± 0.0020 | N/A | N/A | 0.9020 ± 0.0019 | -0.0282 ± 0.0028 | 8.94 ± 2.30 |
| false_alarm | Fixed-H5 | 0.9998 ± 0.0001 | 7.1 ± 2.4 (100% rec) | 0.9726 ± 0.0016 | N/A | N/A | 0.9020 ± 0.0019 | -0.0297 ± 0.0029 | 16.82 ± 0.47 |
| false_alarm | FastRLS | 0.9998 ± 0.0001 | 9.6 ± 3.3 (100% rec) | 0.9809 ± 0.0012 | 0.0000 ± 0.0000 | N/A | 0.9018 ± 0.0018 | -0.0226 ± 0.0025 | 13.84 ± 0.78 |
| false_alarm | CUSUMReset | 0.9997 ± 0.0002 | 9.8 ± 3.4 (100% rec) | 0.9675 ± 0.0024 | 0.0011 ± 0.0010 | 34.6 ± 19.6 | 0.9018 ± 0.0020 | -0.0263 ± 0.0028 | 15.81 ± 1.44 |
| false_alarm | ClairvoyantOracle | 0.9998 ± 0.0001 | 4.9 ± 1.0 (100% rec) | 0.9930 ± 0.0005 | 0.0000 ± 0.0000 | N/A | N/A | 0.0004 ± 0.0009 | 2.93 ± 0.18 |

## Oracle Capture Ratios

*ClairvoyantOracle is an unbuffered expected-rate stochastic reference (using true Poisson means without ACI); values greater than 1.0 occur when ACI-buffered planners serve slightly more realized orders on finite samples.*

| Scenario | Controller | Fulfilment | oracle_capture_vs_greedy | oracle_capture_vs_propmcf |
|---|---|---:|---:|---:|
| stable | ProportionalGreedy | 0.9978 | 0.0000 | -0.3068 |
| stable | ProportionalMCF | 0.9983 | 0.2348 | 0.0000 |
| stable | MaxMinFairShare | 0.9997 | 0.9407 | 0.9225 |
| stable | HORIZON-MCF | 0.9998 | 0.9968 | 0.9958 |
| stable | Fixed-H0 | 0.9984 | 0.3158 | 0.1059 |
| stable | Fixed-H1 | 0.9989 | 0.5295 | 0.3852 |
| stable | Fixed-H2 | 0.9992 | 0.6993 | 0.6071 |
| stable | Fixed-H3 | 0.9995 | 0.8551 | 0.8107 |
| stable | Fixed-H4 | 0.9997 | 0.9327 | 0.9120 |
| stable | Fixed-H5 | 0.9998 | 0.9902 | 0.9872 |
| stable | FastRLS | 0.9998 | 1.0149 | 1.0195 |
| stable | CUSUMReset | 0.9998 | 0.9789 | 0.9724 |
| stable | ClairvoyantOracle | 0.9998 | 1.0000 | 1.0000 |
| drift | ProportionalGreedy | 0.9983 | 0.0000 | -0.3653 |
| drift | ProportionalMCF | 0.9987 | 0.2676 | 0.0000 |
| drift | MaxMinFairShare | 0.9995 | 0.8038 | 0.7321 |
| drift | HORIZON-MCF | 0.9998 | 0.9999 | 0.9999 |
| drift | Fixed-H0 | 0.9990 | 0.4506 | 0.2499 |
| drift | Fixed-H1 | 0.9993 | 0.6286 | 0.4930 |
| drift | Fixed-H2 | 0.9995 | 0.7657 | 0.6801 |
| drift | Fixed-H3 | 0.9997 | 0.9060 | 0.8716 |
| drift | Fixed-H4 | 0.9998 | 0.9639 | 0.9507 |
| drift | Fixed-H5 | 0.9998 | 1.0032 | 1.0044 |
| drift | FastRLS | 0.9998 | 1.0082 | 1.0112 |
| drift | CUSUMReset | 0.9997 | 0.9342 | 0.9102 |
| drift | ClairvoyantOracle | 0.9998 | 1.0000 | 1.0000 |
| shock | ProportionalGreedy | 0.9951 | 0.0000 | -0.4866 |
| shock | ProportionalMCF | 0.9965 | 0.3273 | 0.0000 |
| shock | MaxMinFairShare | 0.9970 | 0.4455 | 0.1757 |
| shock | HORIZON-MCF | 0.9992 | 0.9663 | 0.9499 |
| shock | Fixed-H0 | 0.9940 | -0.2582 | -0.8704 |
| shock | Fixed-H1 | 0.9964 | 0.3179 | -0.0140 |
| shock | Fixed-H2 | 0.9980 | 0.6858 | 0.5329 |
| shock | Fixed-H3 | 0.9987 | 0.8549 | 0.7842 |
| shock | Fixed-H4 | 0.9991 | 0.9320 | 0.8989 |
| shock | Fixed-H5 | 0.9992 | 0.9688 | 0.9536 |
| shock | FastRLS | 0.9992 | 0.9638 | 0.9462 |
| shock | CUSUMReset | 0.9991 | 0.9296 | 0.8954 |
| shock | ClairvoyantOracle | 0.9994 | 1.0000 | 1.0000 |
| shock_in_drift | ProportionalGreedy | 0.9990 | 0.0000 | -0.1762 |
| shock_in_drift | ProportionalMCF | 0.9992 | 0.1498 | 0.0000 |
| shock_in_drift | MaxMinFairShare | 0.9998 | 0.8152 | 0.7826 |
| shock_in_drift | HORIZON-MCF | 0.9999 | 0.9865 | 0.9841 |
| shock_in_drift | Fixed-H0 | 0.9994 | 0.4544 | 0.3582 |
| shock_in_drift | Fixed-H1 | 0.9996 | 0.6468 | 0.5846 |
| shock_in_drift | Fixed-H2 | 0.9997 | 0.7788 | 0.7398 |
| shock_in_drift | Fixed-H3 | 0.9998 | 0.8961 | 0.8778 |
| shock_in_drift | Fixed-H4 | 0.9999 | 0.9605 | 0.9535 |
| shock_in_drift | Fixed-H5 | 0.9999 | 0.9865 | 0.9841 |
| shock_in_drift | FastRLS | 0.9999 | 0.9895 | 0.9876 |
| shock_in_drift | CUSUMReset | 0.9999 | 0.9584 | 0.9510 |
| shock_in_drift | ClairvoyantOracle | 0.9999 | 1.0000 | 1.0000 |
| false_alarm | ProportionalGreedy | 0.9980 | 0.0000 | -0.0663 |
| false_alarm | ProportionalMCF | 0.9981 | 0.0622 | 0.0000 |
| false_alarm | MaxMinFairShare | 0.9997 | 0.9285 | 0.9238 |
| false_alarm | HORIZON-MCF | 0.9998 | 0.9888 | 0.9880 |
| false_alarm | Fixed-H0 | 0.9985 | 0.2393 | 0.1888 |
| false_alarm | Fixed-H1 | 0.9989 | 0.4828 | 0.4485 |
| false_alarm | Fixed-H2 | 0.9992 | 0.6719 | 0.6501 |
| false_alarm | Fixed-H3 | 0.9995 | 0.8114 | 0.7989 |
| false_alarm | Fixed-H4 | 0.9996 | 0.8984 | 0.8917 |
| false_alarm | Fixed-H5 | 0.9998 | 0.9888 | 0.9880 |
| false_alarm | FastRLS | 0.9998 | 1.0152 | 1.0162 |
| false_alarm | CUSUMReset | 0.9997 | 0.9402 | 0.9362 |
| false_alarm | ClairvoyantOracle | 0.9998 | 1.0000 | 1.0000 |

## Central Claim: Phase-Level Non-Inferiority vs. Best Fixed-H

Best `Fixed-H` per phase was pre-selected on an external validation split.

| Scenario | Phase | Target | Best Fixed-H | Target Mean | Fixed Mean | Mean Diff | 95% Student-t CI | Wilcoxon p | Win Rate | Non-Inf (2pp) | Beats Fixed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| stable | calm | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | +0.0000 | [-0.0000, +0.0000] | 0.5 | 6.7% | PASS | NO |
| drift | drift | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | -0.0000 | [-0.0000, +0.0000] | 0.5 | 0.0% | PASS | NO |
| shock | calm | HORIZON-MCF | Fixed-H5 | 0.9996 | 0.9996 | +0.0000 | [-0.0001, +0.0001] | 1 | 20.0% | PASS | NO |
| shock | shock_onset | HORIZON-MCF | Fixed-H5 | 0.9733 | 0.9745 | -0.0012 | [-0.0032, +0.0008] | 0.247 | 43.3% | PASS | NO |
| shock | shock_impact | HORIZON-MCF | Fixed-H5 | 0.9933 | 0.9936 | -0.0002 | [-0.0008, +0.0003] | 0.3741 | 43.3% | PASS | NO |
| shock | persistent_stabilization | HORIZON-MCF | Fixed-H5 | 0.9986 | 0.9986 | -0.0000 | [-0.0001, +0.0001] | 0.8596 | 36.7% | PASS | NO |
| shock_in_drift | calm | HORIZON-MCF | Fixed-H5 | 0.9986 | 0.9987 | -0.0001 | [-0.0002, +0.0001] | 0.5621 | 26.7% | PASS | NO |
| shock_in_drift | drift_pre | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | -0.0000 | [-0.0001, +0.0000] | 0.9187 | 40.0% | PASS | NO |
| shock_in_drift | shock_impact | HORIZON-MCF | Fixed-H5 | 0.9943 | 0.9945 | -0.0002 | [-0.0006, +0.0002] | 0.2941 | 36.7% | PASS | NO |
| shock_in_drift | recovery | HORIZON-MCF | Fixed-H5 | 0.9994 | 0.9993 | +0.0000 | [-0.0001, +0.0001] | 0.4223 | 50.0% | PASS | NO |
| shock_in_drift | drift_post | HORIZON-MCF | Fixed-H5 | 0.9998 | 0.9998 | -0.0000 | [-0.0000, +0.0000] | 0.412 | 26.7% | PASS | NO |
| false_alarm | calm | HORIZON-MCF | Fixed-H5 | 0.9987 | 0.9989 | -0.0002 | [-0.0004, +0.0000] | 0.05054 | 13.3% | PASS | NO |
| false_alarm | outlier_1 | HORIZON-MCF | Fixed-H5 | 0.6072 | 0.6338 | -0.0266 | [-0.0459, -0.0072] | 0.01409 | 16.7% | FAIL | NO |
| false_alarm | between_outliers | HORIZON-MCF | Fixed-H5 | 0.9989 | 0.9991 | -0.0001 | [-0.0003, +0.0001] | 0.3465 | 30.0% | PASS | NO |
| false_alarm | outlier_2 | HORIZON-MCF | Fixed-H5 | 0.6480 | 0.6658 | -0.0178 | [-0.0313, -0.0043] | 0.003159 | 13.3% | FAIL | NO |
| false_alarm | post_outliers | HORIZON-MCF | Fixed-H5 | 0.9993 | 0.9993 | +0.0000 | [+0.0000, +0.0000] | 0.006836 | 33.3% | PASS | YES |
