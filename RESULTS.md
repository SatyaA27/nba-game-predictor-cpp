# NBA Game Prediction System - Performance Results

**Dataset:** 25,145 NBA regular season games (2002-2024)

**Accuracy:** 65.27% (Logistic Regression)
- Random Forest: 64.78%
- XGBoost: 63.53%
- Baseline (always predict home win): 58.77%

**Features:** 48 engineered features
- Rolling 10-game averages (points, assists, rebounds, etc.)
- Cumulative win/loss records
- Days of rest / back-to-back indicators

## C++ vs Python Performance Comparison

| Metric         | Python (sklearn) | C++ (Optimized) | Improvement        |
|----------------|------------------|-----------------|--------------------|
| **Latency**    | 1675.78 μs       | 0.13 μs         | **12,890x faster** |
| **Throughput** | 587 pred/s       | 7.5M pred/s     | **12,500x faster** |
| **Memory**     | 4.68 KB          | 1.90 KB         | **2.5x reduction** |

**Hardware:** Yoga 7 14lAL7, Windows, GCC 8.1.0

**Compilation:** `g++ -std=c++11 -O3 -Wall`

## Validation

10/10 test cases: C++ predictions match Python exactly

## Key Achievements

- Engineered 48 features from raw game data
- Prevented data leakage with proper temporal validation
- Implemented high-performance C++ inference engine
- Latency: **~13,0000x faster**
- Throughput: **~12,500x faster**
- Memory: **2.5x smaller**