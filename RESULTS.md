# Time-Aware Evaluation Results

Generated with:

```bash
uv run --extra dev python Python/scripts/evaluate_walk_forward.py
```

The complete reproducible artifact is
[`results/walk_forward_logistic_regression.json`](results/walk_forward_logistic_regression.json).

## Aggregate Result

The logistic-regression model was evaluated on four held-out NBA seasons. Fold
metrics are weighted by the number of test games:

| Metric | Result |
| --- | ---: |
| Accuracy | 63.62% |
| Always-home baseline accuracy | 55.86% |
| Brier score | 0.2226 |
| Log loss | 0.6360 |
| 10-bin expected calibration error | 3.56% |

## Fold Boundaries

| Season ending | Training ended | Test range | Train | Test | Accuracy | Baseline | Brier | Log loss | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 2018-04-11 | 2018-10-16 to 2019-04-10 | 19,317 | 1,230 | 65.61% | 59.27% | 0.2154 | 0.6200 | 2.97% |
| 2020 | 2019-04-10 | 2019-10-22 to 2020-08-14 | 20,547 | 1,059 | 64.49% | 55.15% | 0.2242 | 0.6406 | 3.81% |
| 2021 | 2020-08-14 | 2020-12-22 to 2021-05-16 | 21,606 | 1,080 | 61.20% | 54.35% | 0.2256 | 0.6412 | 5.28% |
| 2022 | 2021-05-16 | 2021-10-19 to 2022-04-10 | 22,686 | 1,230 | 63.01% | 54.39% | 0.2257 | 0.6434 | 2.41% |

## Methodology

- Source: `data/game.csv`, regular-season games only, using seasons ending in
  2002 or later. The season-ending year comes from `season_id`: `2YYYY` maps to
  `YYYY+1`. IDs and dates are validated, with July/August 2020 retained in the
  2019--20 season and December 2020 assigned to 2020--21.
- Features: 47 pre-game features: season, pre-game records, rest and
  back-to-back indicators, and ten-game rolling team box-score averages.
- Timing: records, rest, and rolling histories are read before the predicted
  game updates either team's state. The test suite verifies that changing a
  future result cannot modify an earlier feature row.
- Validation: each fold trains on all available completed earlier seasons and
  tests exactly one later season. The dates above are checked to be strictly
  non-overlapping.
- Model: `StandardScaler` followed by deterministic logistic regression
  (`random_state=42`, `max_iter=2000`).
- Baseline: always predict that the home team wins. It is an accuracy baseline;
  Brier score and log loss are reported for the probabilistic model only.

## Limitations

- The supplied dataset ends during the season ending in 2023, so 2023 is not
  used as a completed-season test fold.
- The raw data has no 2013 season-ending group after filtering, which is
  preserved rather than silently imputed.
- These features use historical team aggregates only. They do not include
  player availability, injuries, projected lineups, betting odds, or a
  hyperparameter search.
- The original notebook's 65.27% result came from a random stratified split.
  It is not a chronological or walk-forward estimate and is not used here.
- The checked-in C++ weights and ten-case fixtures are legacy exports from the
  notebook. Their parity check validates the runtime, not this walk-forward
  result. Exporting a chosen fold model to C++ is future deployment work.

## C++ Runtime Benchmark

The checksum-protected C++ microbenchmark reached 24.705M predictions/s median
across four independent seven-trial runs on an Apple M5 MacBook Air. Each
measured trial lasted 0.819--0.843 seconds; within-run throughput CV ranged from
0.12% to 0.39%. See [`CPP_Predictor/BENCHMARK.md`](CPP_Predictor/BENCHMARK.md)
for methodology, exact run results, environment, and interpretation limits.
