"""CLI for generating the checked-in time-aware evaluation artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Python" / "src"))

from nba_predictor.evaluate import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "game.csv")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "results" / "walk_forward_logistic_regression.json"
    )
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2019, 2020, 2021, 2022])
    parser.add_argument("--start-season", type=int, default=2002)
    args = parser.parse_args()
    report = run_evaluation(args.data, args.output, args.test_seasons, args.start_season)
    print(json.dumps(report["aggregate_weighted_by_test_games"], indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
