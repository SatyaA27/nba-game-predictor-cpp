# C++ Inference Benchmark

## Verified Local Result

Four independent default benchmark invocations produced median throughputs of
24.689M, 24.692M, 24.717M, and 24.765M predictions/s. The median of those run
medians was 24.705M predictions/s, corresponding to about 0.0405 microseconds
per prediction.

| Run | Predictions/trial | Trial duration range | Median throughput | Min/max throughput | Within-run CV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20,616,841 | 0.832--0.843 s | 24,689,381/s | 24,465,225--24,791,936/s | 0.39% |
| 2 | 20,465,208 | 0.827--0.832 s | 24,691,974/s | 24,601,838--24,754,181/s | 0.19% |
| 3 | 20,281,097 | 0.819--0.823 s | 24,717,289/s | 24,639,343--24,758,032/s | 0.15% |
| 4 | 20,564,882 | 0.829--0.832 s | 24,765,223/s | 24,714,009--24,801,338/s | 0.12% |

The four run medians span 0.31% relative to their mean. Each run measured seven
trials and 142--144 million total predictions after warmup and calibration.

## Environment

- Hardware: Apple M5 MacBook Air, 10 CPU cores, 32 GB memory
- OS: macOS 26.5.1 (25F80), arm64
- Compiler: Apple clang 21.0.0 (`clang-2100.1.1.101`)
- Build: `g++ -std=c++11 -O3 -Wall -Wextra`
- Date: 2026-08-13

## Methodology

The executable validates all 10 Python-exported fixture predictions before
benchmarking. It then:

1. Runs 500,000 untimed warmup predictions.
2. Calibrates one iteration count until a batch takes at least 110% of the
   requested 0.75-second trial target.
3. Reuses that identical iteration count for seven measured trials.
4. Cycles through all 10 fixture inputs rather than repeatedly predicting one
   vector.
5. Accumulates every probability into a volatile checksum and reports each
   trial checksum, preventing dead-code elimination.
6. Uses `std::chrono::steady_clock` and reports median throughput and latency,
   min/max throughput, population coefficient of variation, total measured
   work, and aggregate checksum.

Run the default benchmark from the repository root:

```bash
make -C CPP_Predictor clean all
(cd CPP_Predictor && ./nba_predictor)
```

The duration, trial count, and warmup are configurable:

```bash
(cd CPP_Predictor && ./nba_predictor \
  --trial-seconds 1.0 \
  --trials 9 \
  --warmup-iterations 1000000)
```

## Interpretation

This is a single-threaded, in-process microbenchmark of the 48-feature C++
logistic-regression runtime. It excludes model loading, file I/O, feature
construction, and interprocess or network overhead. The checked-in C++ model is
the legacy notebook export, so its 10/10 parity validates runtime correctness;
it does not validate the separate walk-forward model's predictive metrics.

The defensible concise result is: "24.7M predictions/s median across seven
checksum-protected trials on Apple M5, with 0.12--0.39% within-run CV across
four independent runs." It should not be presented as an end-to-end service
throughput number or compared to notebook startup latency.
