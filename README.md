# NBA Game Prediction System

A machine learning system that predicts NBA game outcomes with 65% accuracy, featuring a high-performance C++ inference engine achieving **13,000x speedup** over Python.


## Overview

This project demonstrates end-to-end ML engineering:
- **Data Engineering:** Processed 25,145 games with feature engineering
- **Model Development:** Trained Logistic Regression achieving 65.27% accuracy
- **Production Optimization:** Implemented C++ inference with <1 μs  latency
- **Performance Engineering:** Achieved ~13,000x speedup vs Python baseline


## Results

### Model Performance
- **Accuracy:** 65.27% (vs 58.77% baseline)
- **Features:** 48 engineered features
- **Data:** NBA regular season games (2002-2024)

### Inference Performance

| Metric         | Python (sklearn) | C++ (Optimized) | Improvement        |
|----------------|------------------|-----------------|--------------------|
| **Latency**    | 1675.78 μs       | 0.13 μs         | **12,890x faster** |
| **Throughput** | 587 pred/s       | 7.5M pred/s     | **12,500x faster** |
| **Memory**     | 4.68 KB          | 1.90 KB         | **2.5x reduction** |


## Tech Stack

**Python:**
- pandas, numpy (data processing)
- scikit-learn (ML models)
- matplotlib (visualization)

**C++:**
- Standard Library (STL)
- C++11 features
- Optimized compilation (`-O3`)


## Key Features

### Feature Engineering
- **Rolling Averages:** 10-game rolling averages for all stats
- **Cumulative Records:** Season win/loss tracking
- **Rest Analysis:** Days of rest, back-to-back game indicators
- **Temporal Validation:** Prevented data leakage with strict chronological splits

### C++ Optimization
- **Manual Implementation:** Logistic regression from scratch
- **Memory Efficient:** Pre-allocated vectors, minimal overhead
- **Compiler Optimization:** `-O3` flag for maximum performance
- **Validation:** 10/10 test cases match Python exactly


## Project Structure

python/          # ML training pipeline
cpp/             # High-performance inference engine
screenshots/     # Performance benchmarks
RESULTS.md       # Detailed performance analysis



##  Quick Start

### Python Training
```bash
cd python
pip install -r requirements.txt
jupyter notebook model_training.ipynb
```

### C++ Inference
```bash
cd cpp
g++ -std=c++11 -O3 -Wall -o nba_predictor main.cpp predictor.cpp
./nba_predictor
```

## Future Improvements

- Multi-threading to support high-throughput batch predictions
- Explicit SIMD optimization (AVX / NEON) for faster inference
- REST API deployment for real-time prediction serving

## Future Model Expansions

- Integration of player-level and lineup-based statistics
- Temporal features (recent form, fatigue, rest days)

## Platform Expansion

- ARM deployment (e.g., Raspberry Pi) for lightweight, low-power inference


## License

MIT License



## Author

**Satya Srinivas Anandh**
- GitHub: [@SatyaA27](https://github.com/SatyaA27)
- LinkedIn: [Satya Srinivas Anandh](https://www.linkedin.com/in/satya-srinivas-anandh-60a6392ab/)
- Email: satyasrinivasanandh@gmail.com



## Acknowledgments

- NBA stats data from Kaggle by Wyatt Walsh: https://www.kaggle.com/datasets/wyattowalsh/basketball


