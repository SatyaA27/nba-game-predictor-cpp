"""Deterministic season-by-season evaluation for the NBA predictor."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS, build_pregame_features, load_regular_season_games


@dataclass(frozen=True)
class FoldMetrics:
    test_season: int
    train_seasons: list[int]
    train_end_date: str
    test_start_date: str
    test_end_date: str
    train_games: int
    test_games: int
    home_win_rate: float
    accuracy: float
    home_win_baseline_accuracy: float
    brier_score: float
    log_loss: float
    expected_calibration_error: float


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    """Calculate equal-width ECE without dropping probabilities at bin edges."""
    bucket = np.minimum((probabilities * bins).astype(int), bins - 1)
    total = len(y_true)
    error = 0.0
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            error += (mask.sum() / total) * abs(y_true[mask].mean() - probabilities[mask].mean())
    return float(error)


def evaluate_walk_forward(features: pd.DataFrame, test_seasons: list[int]) -> list[FoldMetrics]:
    """Train strictly on completed prior seasons and test one later season at a time."""
    all_seasons = sorted(int(season) for season in features["season"].unique())
    results: list[FoldMetrics] = []
    for test_season in test_seasons:
        train_seasons = [season for season in all_seasons if season < test_season]
        train = features.loc[features["season"].isin(train_seasons)].copy()
        test = features.loc[features["season"] == test_season].copy()
        if train.empty or test.empty:
            raise ValueError(f"No data available for test season {test_season}")
        if train["game_date"].max() >= test["game_date"].min():
            raise ValueError(f"Fold {test_season} has overlapping train/test dates")

        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2_000, random_state=42)),
            ]
        )
        x_train, y_train = train.loc[:, FEATURE_COLUMNS], train["home_win"]
        x_test, y_test = test.loc[:, FEATURE_COLUMNS], test["home_win"]
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        y_array = y_test.to_numpy(dtype=int)
        results.append(
            FoldMetrics(
                test_season=test_season,
                train_seasons=train_seasons,
                train_end_date=str(train["game_date"].max().date()),
                test_start_date=str(test["game_date"].min().date()),
                test_end_date=str(test["game_date"].max().date()),
                train_games=len(train),
                test_games=len(test),
                home_win_rate=float(y_array.mean()),
                accuracy=float(accuracy_score(y_array, predictions)),
                home_win_baseline_accuracy=float(accuracy_score(y_array, np.ones_like(y_array))),
                brier_score=float(brier_score_loss(y_array, probabilities)),
                log_loss=float(log_loss(y_array, probabilities, labels=[0, 1])),
                expected_calibration_error=expected_calibration_error(y_array, probabilities),
            )
        )
    return results


def summarize_folds(folds: list[FoldMetrics]) -> dict[str, float]:
    weights = np.array([fold.test_games for fold in folds], dtype=float)
    total = weights.sum()
    metrics = ("accuracy", "home_win_baseline_accuracy", "brier_score", "log_loss", "expected_calibration_error")
    return {metric: float(sum(getattr(fold, metric) * fold.test_games for fold in folds) / total) for metric in metrics}


def run_evaluation(
    csv_path: str | Path,
    output_path: str | Path,
    test_seasons: list[int],
    start_season: int = 2002,
) -> dict[str, object]:
    games = load_regular_season_games(csv_path, start_season=start_season)
    features = build_pregame_features(games)
    folds = evaluate_walk_forward(features, test_seasons)
    source_path = Path(csv_path).resolve()
    repository_root = Path(__file__).resolve().parents[3]
    try:
        dataset_label = str(source_path.relative_to(repository_root))
    except ValueError:
        dataset_label = source_path.name
    report: dict[str, object] = {
        "methodology": {
            "model": "LogisticRegression(StandardScaler, random_state=42, max_iter=2000)",
            "dataset": dataset_label,
            "regular_season_only": True,
            "season_key": "season_id encoded as 2YYYY; evaluated season is YYYY+1",
            "season_id_validation": "Dates must match the encoded season; July/August 2020 are retained in 22019.",
            "start_season": start_season,
            "test_seasons": test_seasons,
            "feature_count": len(FEATURE_COLUMNS),
            "feature_timing": "Each row is emitted before either team receives that game's outcome or box score.",
            "fold_policy": "Train on all completed earlier seasons; test on exactly one later season.",
            "baseline": "Always predict a home-team win. Probability metrics are model-only.",
            "ece": "Equal-width 10-bin expected calibration error.",
        },
        "folds": [asdict(fold) for fold in folds],
        "aggregate_weighted_by_test_games": summarize_folds(folds),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    return report
