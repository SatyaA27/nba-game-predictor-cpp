"""Pre-game feature construction from the raw NBA game log.

Every feature is emitted before the corresponding game updates team state. This
makes the feature table safe to use with time-aware model evaluation.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


STAT_COLUMNS = (
    "pts",
    "fgm",
    "fga",
    "fg_pct",
    "fg3m",
    "fg3a",
    "fg3_pct",
    "ftm",
    "fta",
    "ft_pct",
    "oreb",
    "dreb",
    "reb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
)
ROLLING_COLUMNS = STAT_COLUMNS + ("won",)
FEATURE_COLUMNS = (
    "season",
    "home_wins_before",
    "home_losses_before",
    "away_wins_before",
    "away_losses_before",
    "home_days_rest",
    "away_days_rest",
    "home_back_to_back",
    "away_back_to_back",
    *(f"home_{column}_roll_10" for column in ROLLING_COLUMNS),
    *(f"away_{column}_roll_10" for column in ROLLING_COLUMNS),
)


@dataclass
class TeamSeasonState:
    wins: int = 0
    losses: int = 0
    last_game_date: pd.Timestamp | None = None
    history: dict[str, deque[float]] = field(
        default_factory=lambda: {column: deque(maxlen=10) for column in ROLLING_COLUMNS}
    )


def derive_season_ending_years(season_ids: pd.Series, game_dates: pd.Series) -> pd.Series:
    """Validate ``2YYYY`` season IDs and return their season-ending years.

    ``season_id`` is the stable source of truth: for example, ``22019`` means
    the season that started in 2019 and ended in 2020. Date validation catches
    corrupted IDs while explicitly allowing the July/August 2020 NBA bubble.
    """
    numeric_ids = pd.to_numeric(season_ids, errors="coerce")
    malformed = numeric_ids.isna() | (numeric_ids % 1 != 0)
    if malformed.any():
        examples = season_ids.loc[malformed].head(5).tolist()
        raise ValueError(f"Malformed season_id values: {examples}")

    integer_ids = numeric_ids.astype("int64")
    start_years = integer_ids % 10_000
    malformed = (
        (integer_ids // 10_000 != 2)
        | (start_years < 1946)
        | (start_years > 2100)
    )
    if malformed.any():
        examples = integer_ids.loc[malformed].head(5).tolist()
        raise ValueError(f"Malformed season_id values; expected 2YYYY: {examples}")

    dates = pd.to_datetime(game_dates, errors="coerce", utc=True).dt.tz_localize(None)
    invalid_dates = dates.isna()
    if invalid_dates.any():
        examples = game_dates.loc[invalid_dates].head(5).tolist()
        raise ValueError(f"Malformed game_date values: {examples}")

    in_start_year = (dates.dt.year == start_years) & (dates.dt.month >= 7)
    in_normal_end_year = (dates.dt.year == start_years + 1) & (dates.dt.month <= 6)
    in_2020_bubble = (
        (start_years == 2019)
        & (dates.dt.year == 2020)
        & dates.dt.month.isin([7, 8])
    )
    mismatched = ~(in_start_year | in_normal_end_year | in_2020_bubble)
    if mismatched.any():
        examples = [
            {"season_id": int(integer_ids.loc[index]), "game_date": str(dates.loc[index].date())}
            for index in dates.index[mismatched][:5]
        ]
        raise ValueError(f"season_id values do not match game_date: {examples}")

    return (start_years + 1).rename("season")


def load_regular_season_games(csv_path: str | Path, start_season: int = 2002) -> pd.DataFrame:
    """Load valid regular-season games in a deterministic order."""
    games = pd.read_csv(csv_path)
    games = games.loc[
        (games["season_type"] == "Regular Season")
        & games["wl_home"].isin(["W", "L"])
        & games["wl_away"].isin(["W", "L"])
    ].copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce", utc=True).dt.tz_localize(None)
    games["season"] = derive_season_ending_years(games["season_id"], games["game_date"])
    games = games.loc[games["season"] >= start_season].copy()
    return games.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


def _rolling_mean(state: TeamSeasonState, column: str) -> float:
    values = state.history[column]
    return float(sum(values) / len(values)) if values else 0.0


def _rest_days(state: TeamSeasonState, game_date: pd.Timestamp) -> float:
    if state.last_game_date is None:
        return 7.0
    return float(max((game_date - state.last_game_date).days, 0))


def _pre_game_features(
    row: pd.Series,
    home: TeamSeasonState,
    away: TeamSeasonState,
) -> dict[str, float | int | pd.Timestamp]:
    game_date = row["game_date"]
    home_rest = _rest_days(home, game_date)
    away_rest = _rest_days(away, game_date)
    features: dict[str, float | int | pd.Timestamp] = {
        "game_id": row["game_id"],
        "game_date": game_date,
        "season": int(row["season"]),
        "home_wins_before": home.wins,
        "home_losses_before": home.losses,
        "away_wins_before": away.wins,
        "away_losses_before": away.losses,
        "home_days_rest": home_rest,
        "away_days_rest": away_rest,
        "home_back_to_back": int(home_rest <= 1.0),
        "away_back_to_back": int(away_rest <= 1.0),
    }
    for column in ROLLING_COLUMNS:
        features[f"home_{column}_roll_10"] = _rolling_mean(home, column)
        features[f"away_{column}_roll_10"] = _rolling_mean(away, column)
    features["home_win"] = int(row["wl_home"] == "W")
    return features


def _update_state(state: TeamSeasonState, row: pd.Series, side: str, won: bool) -> None:
    if won:
        state.wins += 1
    else:
        state.losses += 1
    for column in STAT_COLUMNS:
        value = row[f"{column}_{side}"]
        state.history[column].append(0.0 if pd.isna(value) else float(value))
    state.history["won"].append(float(won))
    state.last_game_date = row["game_date"]


def build_pregame_features(games: pd.DataFrame) -> pd.DataFrame:
    """Build one all-numeric pre-game feature row per game.

    Team state resets by season. For each game, both teams' features are read
    before either outcome or box score is inserted into state.
    """
    required = {
        "game_id", "game_date", "season", "team_id_home", "team_id_away", "wl_home", "wl_away",
        *(f"{column}_{side}" for column in STAT_COLUMNS for side in ("home", "away")),
    }
    missing = required.difference(games.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    ordered = games.sort_values(["game_date", "game_id"], kind="stable")
    states: dict[tuple[int, int], TeamSeasonState] = defaultdict(TeamSeasonState)
    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for _, row in ordered.iterrows():
        season = int(row["season"])
        home = states[(season, int(row["team_id_home"]))]
        away = states[(season, int(row["team_id_away"]))]
        rows.append(_pre_game_features(row, home, away))
        home_won = row["wl_home"] == "W"
        _update_state(home, row, "home", home_won)
        _update_state(away, row, "away", not home_won)
    return pd.DataFrame(rows)
