# Supplementary Stress Analysis

**Seeds 2000..2014, separate from the six locked Round 1 benchmarks (TEST_SEEDS 1000..1029).**

This run used 15 seeds (2000..2014), 350 steps per episode, and a regime change at step 150. All 165 episodes completed with zero fleet, observation, or dispatch invariant violations.

- **stale_forecaster_shock** repeats the last pre-shock RLS forecasts after the persistent 5× jump. The adaptive and fixed-horizon policies share the upstream failure, the ACI method, and the MCF dispatcher.
- **tight_spatial_inversion** swaps rates of 8.1 and 2.7 requests per step between the two four-zone groups. Mean citywide load is 43.2 requests per step for 48 vehicles with unit capacity. Each relocation batch has a 15% chance of one extra step.

Post-shock fulfilment includes the queue entering the shock. Queue slope is the whole-episode slope of backlog in requests per step. Recovery rate is the share of seeds meeting the runner’s recovery rule before the episode ends.

| Scenario | Controller | Fulfilment | Post-shock fulfilment | Queue slope | Jain’s index | Recovered |
|---|---|---:|---:|---:|---:|---:|
| stale_forecaster_shock | HORIZON-MCF | 99.7071% | 99.5606% | 0.111927 | 0.939417 | 0/15 (0.0%) |
| stale_forecaster_shock | Fixed-H5 | 99.7749% | 99.6623% | 0.080824 | 0.951181 | 0/15 (0.0%) |
| stale_forecaster_shock | Fixed-H0 | 99.3248% | 98.9884% | 0.331331 | 0.911908 | 3/15 (20.0%) |
| stale_forecaster_shock | ProportionalMCF | 99.5372% | 99.3069% | 0.170943 | 0.912318 | 3/15 (20.0%) |
| tight_spatial_inversion | HORIZON-MCF | 99.5655% | 99.2536% | -0.334634 | 0.951519 | 15/15 (100.0%) |
| tight_spatial_inversion | Fixed-H0 | 96.8788% | 94.7642% | 0.959793 | 0.973736 | 15/15 (100.0%) |
| tight_spatial_inversion | Fixed-H5 | 99.5561% | 99.2382% | -0.320793 | 0.950437 | 15/15 (100.0%) |
| tight_spatial_inversion | FastRLS | 99.6244% | 99.3479% | -0.202007 | 0.924840 | 13/15 (86.7%) |
| tight_spatial_inversion | CUSUMReset | 99.2643% | 98.7382% | -0.017346 | 0.961984 | 15/15 (100.0%) |
| tight_spatial_inversion | ProportionalMCF | 98.7827% | 97.9130% | 0.201725 | 0.976116 | 15/15 (100.0%) |
| tight_spatial_inversion | ProportionalGreedy | 98.4725% | 97.3900% | 0.310270 | 0.984241 | 15/15 (100.0%) |

In Stress A, the shocked zone’s trusted horizon reached zero during the first 10 post-shock steps on 15/15 seeds.

## Paired comparisons against HORIZON-MCF

Differences are HORIZON-MCF minus the named controller on the same seed. The intervals are Student-t 95% CIs for the mean paired difference. Wilcoxon signed-rank p-values are two-sided and unadjusted. Fulfilment and recovery differences use proportions.

| Scenario | Comparison controller | Metric | Pairs | Mean difference | Paired 95% CI | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| stale_forecaster_shock | Fixed-H5 | Fulfilment | 15 | -0.000678 | [-0.001939, +0.000583] | 0.492188 |
| stale_forecaster_shock | Fixed-H5 | Post-shock fulfilment | 15 | -0.001017 | [-0.002911, +0.000877] | 0.464844 |
| stale_forecaster_shock | Fixed-H5 | Queue slope | 15 | +0.031103 | [+0.004818, +0.057388] | 0.00335693 |
| stale_forecaster_shock | Fixed-H5 | Jain’s index | 15 | -0.011763 | [-0.016637, -0.006890] | 6.10352e-05 |
| stale_forecaster_shock | Fixed-H5 | Recovery rate | 15 | +0.000000 | [+0.000000, +0.000000] | 1 |
| stale_forecaster_shock | Fixed-H0 | Fulfilment | 15 | +0.003823 | [+0.002160, +0.005486] | 0.000183105 |
| stale_forecaster_shock | Fixed-H0 | Post-shock fulfilment | 15 | +0.005722 | [+0.003238, +0.008206] | 0.000183105 |
| stale_forecaster_shock | Fixed-H0 | Queue slope | 15 | -0.219404 | [-0.289845, -0.148963] | 6.10352e-05 |
| stale_forecaster_shock | Fixed-H0 | Jain’s index | 15 | +0.027510 | [+0.017702, +0.037318] | 6.10352e-05 |
| stale_forecaster_shock | Fixed-H0 | Recovery rate | 15 | -0.200000 | [-0.429287, +0.029287] | 0.25 |
| stale_forecaster_shock | ProportionalMCF | Fulfilment | 15 | +0.001699 | [+0.000570, +0.002829] | 0.00671387 |
| stale_forecaster_shock | ProportionalMCF | Post-shock fulfilment | 15 | +0.002537 | [+0.000843, +0.004230] | 0.00671387 |
| stale_forecaster_shock | ProportionalMCF | Queue slope | 15 | -0.059017 | [-0.092737, -0.025297] | 0.000427246 |
| stale_forecaster_shock | ProportionalMCF | Jain’s index | 15 | +0.027099 | [+0.017143, +0.037055] | 6.10352e-05 |
| stale_forecaster_shock | ProportionalMCF | Recovery rate | 15 | -0.200000 | [-0.429287, +0.029287] | 0.25 |
| tight_spatial_inversion | Fixed-H0 | Fulfilment | 15 | +0.026867 | [+0.024691, +0.029042] | 6.10352e-05 |
| tight_spatial_inversion | Fixed-H0 | Post-shock fulfilment | 15 | +0.044893 | [+0.041473, +0.048314] | 6.10352e-05 |
| tight_spatial_inversion | Fixed-H0 | Queue slope | 15 | -1.294427 | [-1.383492, -1.205362] | 6.10352e-05 |
| tight_spatial_inversion | Fixed-H0 | Jain’s index | 15 | -0.022217 | [-0.027954, -0.016481] | 6.10352e-05 |
| tight_spatial_inversion | Fixed-H0 | Recovery rate | 15 | +0.000000 | [+0.000000, +0.000000] | 1 |
| tight_spatial_inversion | Fixed-H5 | Fulfilment | 15 | +0.000094 | [-0.000374, +0.000561] | 0.302795 |
| tight_spatial_inversion | Fixed-H5 | Post-shock fulfilment | 15 | +0.000154 | [-0.000660, +0.000967] | 0.302795 |
| tight_spatial_inversion | Fixed-H5 | Queue slope | 15 | -0.013841 | [-0.043203, +0.015520] | 0.135376 |
| tight_spatial_inversion | Fixed-H5 | Jain’s index | 15 | +0.001082 | [-0.001617, +0.003781] | 0.207764 |
| tight_spatial_inversion | Fixed-H5 | Recovery rate | 15 | +0.000000 | [+0.000000, +0.000000] | 1 |
| tight_spatial_inversion | FastRLS | Fulfilment | 15 | -0.000589 | [-0.001130, -0.000049] | 0.0352783 |
| tight_spatial_inversion | FastRLS | Post-shock fulfilment | 15 | -0.000943 | [-0.001869, -0.000017] | 0.0637207 |
| tight_spatial_inversion | FastRLS | Queue slope | 15 | -0.132627 | [-0.178787, -0.086466] | 0.000427246 |
| tight_spatial_inversion | FastRLS | Jain’s index | 15 | +0.026679 | [+0.023503, +0.029855] | 6.10352e-05 |
| tight_spatial_inversion | FastRLS | Recovery rate | 15 | +0.133333 | [-0.061523, +0.328190] | 0.5 |
| tight_spatial_inversion | CUSUMReset | Fulfilment | 15 | +0.003012 | [+0.001814, +0.004211] | 0.00012207 |
| tight_spatial_inversion | CUSUMReset | Post-shock fulfilment | 15 | +0.005154 | [+0.003133, +0.007175] | 6.10352e-05 |
| tight_spatial_inversion | CUSUMReset | Queue slope | 15 | -0.317288 | [-0.386088, -0.248488] | 6.10352e-05 |
| tight_spatial_inversion | CUSUMReset | Jain’s index | 15 | -0.010465 | [-0.014687, -0.006243] | 0.000305176 |
| tight_spatial_inversion | CUSUMReset | Recovery rate | 15 | +0.000000 | [+0.000000, +0.000000] | 1 |
| tight_spatial_inversion | ProportionalMCF | Fulfilment | 15 | +0.007828 | [+0.006779, +0.008877] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalMCF | Post-shock fulfilment | 15 | +0.013406 | [+0.011636, +0.015176] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalMCF | Queue slope | 15 | -0.536359 | [-0.559579, -0.513139] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalMCF | Jain’s index | 15 | -0.024598 | [-0.030321, -0.018874] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalMCF | Recovery rate | 15 | +0.000000 | [+0.000000, +0.000000] | 1 |
| tight_spatial_inversion | ProportionalGreedy | Fulfilment | 15 | +0.010930 | [+0.009725, +0.012135] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalGreedy | Post-shock fulfilment | 15 | +0.018636 | [+0.016645, +0.020627] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalGreedy | Queue slope | 15 | -0.644904 | [-0.685780, -0.604028] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalGreedy | Jain’s index | 15 | -0.032722 | [-0.039518, -0.025926] | 6.10352e-05 |
| tight_spatial_inversion | ProportionalGreedy | Recovery rate | 15 | +0.000000 | [+0.000000, +0.000000] | 1 |
