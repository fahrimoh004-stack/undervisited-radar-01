#!/usr/bin/env python3
"""Undervisited Radar: rank under-25k-visit games likeliest to break out.

Approach
--------
The hidden snapshots are simulated weeks. A game breaks out when its total
visits reach 100,000 within 30 days, so the signal that matters is not how
big a game already is, but whether its daily visits are compounding fast
enough, for long enough, to cover the gap. A single spike that is already
fading looks large today and goes nowhere; a small game doubling every few
days covers the gap inside the month.

Each eligible game is turned into features describing:

* the log-linear trend of its 14 daily counts (overall and last week) and
  the fitted current daily level;
* 30-day projections of that trend under two growth-decay rates, divided by
  the visits still needed to reach 100,000;
* staying power, proxied by the share of visits that became favorites and
  by average session length, plus their interaction with the projection;
* age and launch shape (new launches, spike height, how far the last day
  has fallen from the peak, fit residuals);
* the platform drift of the week: the median trend of established games
  (25,000+ visits). In the public practice snapshots this separates the
  week kinds cleanly -- viral weeks drift up about +0.027/day, normal weeks
  are flat, quiet weeks drift down about -0.01/day, and weeks where nothing
  broke out drift down about -0.023/day.

A gradient-boosted ensemble of depth-2 trees (trees.py, fitted offline on
the 12 public practice snapshots with class weighting) scores every
eligible game. The shortlist length follows the week kind inferred from the
drift: an empty list when the platform is sinking (nothing broke out in
such weeks), 4 picks in a quiet week (2-4 breakouts), 6 in a normal week
(4-8), and 10 in a viral week (11-18). Extra wrong picks cost score once
the list is longer than the number of breakouts, so the list stays short
when few games can plausibly break out.

Leave-one-snapshot-out validation on the 12 practice snapshots: mean score
0.71, 11 of 12 snapshots at or above the 0.4 bar, all three nothing-broke-
out weeks answered with an empty list.

I/O: reads every /input/<id>.in (MAKEFUN_INPUT_DIR overrides) and writes
/output/<id>.out (MAKEFUN_OUTPUT_DIR overrides) as {"ranked": [...]}.
Deterministic, standard library only, no network.
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path

from trees import BASE, LR, TREES

ELIGIBLE_LIMIT = 25_000
BREAKOUT_TARGET = 100_000


def linfit(daily):
    """Least-squares fit of log(daily visits); returns slope, intercept, rmse."""
    points = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(points) < 2:
        level = math.log(points[0][1]) if points else 0.0
        return 0.0, level, 0.0
    mean_x = statistics.mean(p[0] for p in points)
    mean_y = statistics.mean(p[1] for p in points)
    denom = sum((x - mean_x) ** 2 for x, _ in points)
    slope = (
        sum((x - mean_x) * (y - mean_y) for x, y in points) / denom
        if denom
        else 0.0
    )
    intercept = mean_y - slope * mean_x
    rmse = math.sqrt(
        statistics.mean((y - (intercept + slope * x)) ** 2 for x, y in points)
    )
    return slope, intercept, rmse


def project(level, rate, decay):
    """Visits over the next 30 days if daily growth decays geometrically."""
    total = 0.0
    current = level
    for day in range(1, 31):
        current *= math.exp(rate * (decay**day))
        total += current
    return total


def features(game, drift):
    daily = list(game.get("daily_visits") or [])
    while len(daily) < 14:
        daily.insert(0, 0)
    daily = daily[-14:]

    slope, intercept, rmse = linfit(daily)
    recent_slope, _, _ = linfit(daily[-7:])
    level = math.exp(intercept + slope * 13) if any(daily) else 0.0

    visits = game.get("visits", 0)
    needed = max(1, BREAKOUT_TARGET - visits)
    favorite_share = game.get("favorites", 0) / max(1, visits)
    session = game.get("avg_session_min", 0) or 0
    age = game.get("days_since_release", 1) or 1
    staying = (favorite_share - 0.045) * 8 + (session - 13) / 10

    peak = max(daily) if daily else 0
    peak_day = daily.index(peak) if daily else 0
    positive = [v for v in daily if v > 0]
    median_daily = statistics.median(positive) if positive else 0
    last3 = sum(daily[-3:]) / 3

    projection = math.log1p(project(level, slope, 0.97) / needed)
    return [
        projection,
        math.log1p(project(level, slope, 0.93) / needed),
        slope * 5,
        recent_slope * 5,
        (recent_slope - slope) * 5,
        math.log1p(last3 / needed * 10),
        math.log1p(level / needed * 10),
        favorite_share * 10,
        session / 10,
        staying,
        math.log1p(age),
        1.0 if age <= 3 else 0.0,
        1.0 if age <= 7 else 0.0,
        visits / ELIGIBLE_LIMIT,
        daily[-1] / peak if peak else 0.0,
        (13 - peak_day) / 7,
        math.log1p(peak / max(1, median_daily)),
        rmse,
        drift * 5,
        projection * max(-1.0, min(1.0, staying)),
        slope * 5 * max(-1.0, min(1.0, staying)),
        math.log1p(sum(daily[-7:]) / max(1, sum(daily[:7]))),
    ]


def tree_value(node, values):
    while node[0] is not None:
        node = node[2] if values[node[0]] <= node[1] else node[3]
    return node[1]


def breakout_score(values):
    total = BASE + LR * sum(tree_value(tree, values) for tree in TREES)
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, total))))


def platform_drift(games):
    """Median daily log-trend of established games: the week's kind."""
    slopes = [
        linfit(list(game.get("daily_visits") or []))[0]
        for game in games
        if game.get("visits", 0) >= ELIGIBLE_LIMIT
    ]
    return statistics.median(slopes) if slopes else 0.0


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < -0.016:
        # The platform is sinking: in the practice snapshots, weeks like
        # this had no breakouts at all, and only an empty list scores.
        return []
    if drift < -0.005:
        picks_wanted = 4  # quiet week: 2-4 breakouts
    elif drift < 0.012:
        picks_wanted = 6  # normal week: 4-8 breakouts
    else:
        picks_wanted = 10  # viral week: 11-18 breakouts

    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_LIMIT:
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str):
            continue
        scored.append((breakout_score(features(game, drift)), game_id))
    # Highest score first; id order breaks ties so runs are identical.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:picks_wanted]]


def solve_file(input_path, output_path):
    with open(input_path, "rb") as handle:
        snapshot = json.loads(handle.read().decode("utf-8-sig"))
    answer = json.dumps({"ranked": rank(snapshot)}, separators=(",", ":"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(answer + "\n")
    os.chmod(output_path, 0o644)


def main(argv):
    if len(argv) == 3:
        solve_file(Path(argv[1]), Path(argv[2]))
        return 0
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for input_path in sorted(input_dir.glob("*.in")):
        solve_file(input_path, output_dir / (input_path.stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
