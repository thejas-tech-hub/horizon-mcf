# Isolated scalability benchmark

Python 3.11.9 on Windows AMD64. Seed 42, 30 warm-up and 100 timed decisions per city size.

Each city uses a fresh planner and a seeded stream of valid observations on a dense directed graph. Timings use wall-clock milliseconds. Observation generation, benchmark-side invariant checks, and artifact writing are outside the measured interval. Total percentiles come from the per-decision totals. Conservation checks cover warm-up and timed decisions.

| Zones | Fleet | Stage 1 p50 | Stage 1 p95 | Stage 2 p50 | Stage 2 p95 | Total p50 | Total p95 | Conservation violations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 48 | 1.029 | 1.404 | 0.182 | 0.218 | 1.213 | 1.609 | 0 |
| 15 | 90 | 1.914 | 2.467 | 0.445 | 0.578 | 2.356 | 3.048 | 0 |
| 30 | 180 | 3.444 | 4.110 | 1.339 | 1.554 | 4.802 | 5.889 | 0 |
| 50 | 300 | 5.828 | 6.267 | 3.442 | 3.788 | 9.330 | 10.102 | 0 |
| 100 | 600 | 11.795 | 13.612 | 13.523 | 15.049 | 25.472 | 30.463 | 0 |
