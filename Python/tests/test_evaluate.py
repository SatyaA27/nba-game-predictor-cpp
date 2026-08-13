import pandas as pd

from nba_predictor.evaluate import evaluate_walk_forward, expected_calibration_error
from nba_predictor.features import FEATURE_COLUMNS


def test_expected_calibration_error_handles_probability_one() -> None:
    assert expected_calibration_error(pd.Series([1, 0]).to_numpy(), pd.Series([1.0, 0.0]).to_numpy()) == 0.0


def test_walk_forward_uses_only_prior_seasons() -> None:
    rows = []
    for season in (2020, 2021, 2022):
        for index in range(4):
            row = {feature: float(index) for feature in FEATURE_COLUMNS}
            row.update(
                {
                    "season": season,
                    "game_date": pd.Timestamp(f"{season - 1}-10-{index + 1:02d}"),
                    "home_win": index % 2,
                }
            )
            rows.append(row)
    folds = evaluate_walk_forward(pd.DataFrame(rows), [2021, 2022])
    assert folds[0].train_seasons == [2020]
    assert folds[1].train_seasons == [2020, 2021]
    assert folds[0].train_end_date < folds[0].test_start_date
