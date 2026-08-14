import pandas as pd
import pytest

from nba_predictor.features import (
    FEATURE_COLUMNS,
    STAT_COLUMNS,
    build_pregame_features,
    derive_season_ending_years,
)


def game(game_id: int, date: str, home: int, away: int, home_won: bool, home_points: float) -> dict[str, object]:
    row: dict[str, object] = {
        "game_id": game_id,
        "game_date": pd.Timestamp(date),
        "season": 2022,
        "team_id_home": home,
        "team_id_away": away,
        "wl_home": "W" if home_won else "L",
        "wl_away": "L" if home_won else "W",
    }
    for stat in STAT_COLUMNS:
        row[f"{stat}_home"] = home_points if stat == "pts" else 1.0
        row[f"{stat}_away"] = 90.0 if stat == "pts" else 1.0
    return row


def test_features_use_only_completed_prior_games() -> None:
    games = pd.DataFrame(
        [
            game(1, "2021-10-01", 1, 2, True, 100.0),
            game(2, "2021-10-03", 1, 3, False, 999.0),
        ]
    )
    features = build_pregame_features(games)
    first, second = features.iloc[0], features.iloc[1]
    assert first.home_wins_before == 0
    assert first.home_pts_roll_10 == 0.0
    assert second.home_wins_before == 1
    assert second.home_losses_before == 0
    assert second.home_pts_roll_10 == 100.0


def test_future_outcomes_do_not_change_earlier_feature_rows() -> None:
    games = pd.DataFrame(
        [
            game(1, "2021-10-01", 1, 2, True, 100.0),
            game(2, "2021-10-03", 1, 3, False, 111.0),
            game(3, "2021-10-05", 1, 4, True, 222.0),
        ]
    )
    changed = games.copy()
    changed.loc[2, "wl_home"] = "L"
    changed.loc[2, "wl_away"] = "W"
    changed.loc[2, "pts_home"] = 9_999.0
    original_features = build_pregame_features(games)
    changed_features = build_pregame_features(changed)
    pd.testing.assert_frame_equal(original_features.iloc[:2], changed_features.iloc[:2])


def test_feature_schema_is_complete_and_numeric() -> None:
    games = pd.DataFrame([game(1, "2021-10-01", 1, 2, True, 100.0)])
    features = build_pregame_features(games)
    assert tuple(features.loc[:, FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert not features.loc[:, FEATURE_COLUMNS].isna().any().any()


def test_season_id_keeps_bubble_games_in_2019_20_season() -> None:
    season_ids = pd.Series([22019, 22019, 22019, 22020])
    game_dates = pd.Series(
        pd.to_datetime(["2019-10-22", "2020-07-30", "2020-08-14", "2020-12-22"])
    )
    seasons = derive_season_ending_years(season_ids, game_dates)
    assert seasons.tolist() == [2020, 2020, 2020, 2021]


@pytest.mark.parametrize("season_id", [2019, 32019, 22019.5, "not-a-season", None])
def test_malformed_season_ids_are_rejected(season_id: object) -> None:
    with pytest.raises(ValueError, match="Malformed season_id"):
        derive_season_ending_years(
            pd.Series([season_id]),
            pd.Series(pd.to_datetime(["2019-10-22"])),
        )


def test_season_id_date_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="do not match game_date"):
        derive_season_ending_years(
            pd.Series([22019]),
            pd.Series(pd.to_datetime(["2020-12-22"])),
        )
