#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

The grader runs this once per snapshot: it reads one snapshot JSON
from /input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
Locally: python3 main.py <input file or directory> [output directory].

Pure standard library, deterministic, no network, no randomness.

The forecast works in three layers:

1. Week shape. The platform's drift is the median, over the
   established games (25,000 visits or more), of the ratio between
   the visits of the last 7 days and the first 7 days. A falling
   platform means no breakout at all; a flat one a few; a rising
   one a flood. The number of picks follows the shape, sitting at
   the low end of each week type's breakout range, because every
   extra pick past the true breakout count only grows the score's
   denominator: drift < 0.90 -> 0 picks; < 0.99 -> 3; < 1.10 -> 5;
   otherwise 10.

2. Two independent rankers score every eligible game (< 25,000
   visits):
   (a) A logistic model over twelve per-game features (how far the
       recent daily level is from the rate still needed to reach
       100k, the 7-day and 5-day growth slopes, the last-3-days
       jump, favorites share, session length, spike size, history
       coverage, total visits, age, and whether the peak is recent).
       The weights were fitted on the 12 public practice snapshots
       with Newton iterations and an L2 penalty.
   (b) A forward projection: the game's recent daily level times a
       30-day multiplier from its growth slope, nudged up by
       favorites share and long sessions (both predict that growth
       keeps going). A one-day spike (peak more than 5x the series
       median) is capped at a small multiplier, because spikes fade
       within days. New launches with little history get their
       growth from a slope over their nonzero days, with a 0.10/day
       prior when there are too few points to fit.

3. The final order blends the two rankings by average rank (0.7
   logistic, 0.3 projection), and the top picks for the week shape
   are the answer.
"""

import json
import math
import os
import sys

GOAL_VISITS = 100000
ELIGIBLE_VISITS = 25000
FORECAST_DAYS = 30

# --- Logistic model, Newton-fitted on the 12 practice snapshots. ---
# Features, in order: reach5, reach3, slope7, slope5, jump3, fav_rate,
# session, spike, coverage, log_visits, log_age, peak_recent
# (see feature_vector() for the definitions).
FEATURE_WEIGHTS = [
    0.0828,   # reach5: recent 5-day level vs the rate still needed
    0.5414,   # reach3: recent 3-day level vs the rate still needed
    0.6114,   # slope7: 7-day log slope
    0.4283,   # slope5: 5-day log slope
    0.0930,   # jump3: last 3 days vs the 3 before them
    0.3519,   # fav_rate: favorites share of visits
    0.2049,   # session: average session length
    -0.4592,  # spike: peak vs median daily visits
    -0.0537,  # coverage: fraction of days with visits
    0.2393,   # log_visits: total visits
    -0.3473,  # log_age: days since release
    0.4256,   # peak_recent: peak day within the last 3 days
]
FEATURE_MEANS = [
    -3.7252, -3.3640, 0.0140, 0.0284, 0.6015, 0.0525,
    0.6940, 0.6744, 0.8523, 0.8059, 0.7146, 0.3914,
]
FEATURE_SCALES = [
    1.8767, 1.6219, 0.0733, 0.1321, 1.7139, 0.0298,
    0.3838, 0.8260, 0.2877, 0.1316, 0.3163, 0.4881,
]
FEATURE_BIAS = -4.6839

# --- Week shape: drift cutoffs and pick counts. ---
DRIFT_DEAD = 0.90
DRIFT_QUIET = 0.99
DRIFT_BUSY = 1.10
PICKS_QUIET = 3
PICKS_NORMAL = 5
PICKS_VIRAL = 10

# --- Rank blend: logistic share vs projection share. ---
BLEND_LOGISTIC = 0.7

# --- Forward projection constants. ---
PROJECTION_DAYS = 7.0      # multiplier horizon: exp(7 * growth)
FAVORITES_LIFT = 0.25     # extra multiplier per unit favorites share
SESSION_LIFT = 1.0         # extra multiplier for long sessions
SPIKE_RATIO = 5.0         # peak/median above this counts as a spike
SPIKE_MULTIPLIER = 0.2    # flat multiplier for spike games
MULTIPLIER_CAP = 25.0     # cap on the growth multiplier
NEW_GAME_PRIOR = 0.10     # growth prior (per day) for very new games


def _median(numbers):
    """Median of a list; 0.0 when the list is empty."""
    if not numbers:
        return 0.0
    ordered = sorted(numbers)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _log_median(days):
    """Median of log(d) over the positive days; None if there are none."""
    logs = [math.log(d) for d in days if d > 0]
    if not logs:
        return None
    return _median(logs)


def _window_slope(early_days, late_days, span):
    """Per-day log slope from the median of one window to another."""
    start = _log_median(early_days)
    end = _log_median(late_days)
    if start is None or end is None:
        return 0.0
    return (end - start) / span


def _point_slope(days):
    """Least-squares log slope over a game's nonzero days."""
    points = [(i, math.log(d)) for i, d in enumerate(days) if d > 0]
    if len(points) < 2:
        return NEW_GAME_PRIOR
    n = float(len(points))
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    spread = sum((p[0] - mean_x) ** 2 for p in points)
    if spread == 0.0:
        return NEW_GAME_PRIOR
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / spread


def summarize(game):
    """One dict of derived statistics for a game, computed once."""
    days = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    favorites = game.get("favorites", 0)
    session = game.get("avg_session_min", 0.0) or 0.0
    age = max(game.get("days_since_release", 1) or 1, 1)
    nonzero = sum(1 for d in days if d > 0)
    middle = _median(days)
    peak = max(days) if days else 0
    spike = (peak / middle) if middle > 0 else 0.0
    need = max((GOAL_VISITS - visits) / float(FORECAST_DAYS), 1.0)
    recent5 = _median(days[-5:]) if days else 0.0
    recent3 = (sum(days[-3:]) / 3.0) if days else 0.0
    previous3 = (sum(days[-6:-3]) / 3.0) if len(days) >= 6 else recent3
    peak_day = days.index(peak) if days else 0
    return {
        "days": days,
        "visits": visits,
        "age": age,
        "count": len(days),
        "nonzero": nonzero,
        "median": middle,
        "peak": peak,
        "spike": spike,
        "need": need,
        "recent5": recent5,
        "recent3": recent3,
        "previous3": previous3,
        "fav_rate": (favorites / visits) if visits > 0 else 0.0,
        "session": session,
        "peak_day": peak_day,
    }


def feature_vector(summary):
    """The twelve logistic features, in FEATURE_WEIGHTS order."""
    days = summary["days"]
    return [
        math.log(max(summary["recent5"], 1.0) / summary["need"]),
        math.log(max(summary["recent3"], 1.0) / summary["need"]),
        _window_slope(days[:7], days[-7:], 7.0),
        _window_slope(days[:5], days[-5:], 5.0),
        math.log((summary["recent3"] + 1.0) / (summary["previous3"] + 1.0)),
        summary["fav_rate"],
        min(summary["session"], 40.0) / 20.0,
        math.log(max(summary["spike"], 1.0)),
        summary["nonzero"] / 14.0,
        math.log(max(summary["visits"], 1)) / 10.0,
        math.log(summary["age"]) / 5.0,
        1.0 if summary["peak_day"] >= summary["count"] - 3 else 0.0,
    ]


def breakout_probability(vector):
    """Logistic probability from the standardized features."""
    z = FEATURE_BIAS
    for weight, mean, scale, value in zip(
            FEATURE_WEIGHTS, FEATURE_MEANS, FEATURE_SCALES, vector):
        z += weight * (value - mean) / scale
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    exp_z = math.exp(z) if z > -700 else 0.0
    return exp_z / (1.0 + exp_z)


def projected_total(summary):
    """Predicted total visits after 30 days, as a share of 100k."""
    days = summary["days"]
    if summary["nonzero"] >= 8:
        growth = _window_slope(days[:7], days[-7:], 7.0)
        level = _median(days[-5:])
    else:
        growth = _point_slope(days)
        live_days = [d for d in days if d > 0]
        level = (sum(live_days) / len(live_days)) if live_days else 0.0
    growth = max(min(growth, 0.30), -0.20)

    if summary["spike"] > SPIKE_RATIO and summary["nonzero"] >= 8:
        multiplier = SPIKE_MULTIPLIER
    else:
        fav_lift = 1.0 + FAVORITES_LIFT * max(summary["fav_rate"] - 0.05, 0.0) * 10.0
        sess_lift = 1.0 + SESSION_LIFT * max(min(summary["session"], 30.0) - 12.0, 0.0) / 18.0
        multiplier = min(
            math.exp(PROJECTION_DAYS * growth) * fav_lift * sess_lift,
            MULTIPLIER_CAP)
    return (summary["visits"] + FORECAST_DAYS * level * multiplier) / float(GOAL_VISITS)


def week_picks(games):
    """How many picks this week's platform drift calls for."""
    ratios = []
    for game in games:
        if game.get("visits", 0) < ELIGIBLE_VISITS:
            continue
        days = game.get("daily_visits") or []
        if len(days) < 2:
            continue
        early = sum(days[:7])
        late = sum(days[-7:])
        if early > 0:
            ratios.append(late / early)
    if len(ratios) < 10:
        # Too few established games to trust the drift: fall back to
        # every game with a usable history, so the estimate still
        # exists instead of defaulting to a flat week.
        ratios = []
        for game in games:
            days = game.get("daily_visits") or []
            if len(days) < 2:
                continue
            early = sum(days[:7])
            late = sum(days[-7:])
            if early > 0:
                ratios.append(late / early)
    drift = _median(ratios) if ratios else 1.0
    if drift < DRIFT_DEAD:
        return 0
    if drift < DRIFT_QUIET:
        return PICKS_QUIET
    if drift < DRIFT_BUSY:
        return PICKS_NORMAL
    return PICKS_VIRAL


def order_ids(games):
    """Eligible game ids, best first, by the blended rank order."""
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str):
            continue
        summary = summarize(game)
        probability = breakout_probability(feature_vector(summary))
        projection = projected_total(summary)
        scored.append((game_id, probability, projection))
    if not scored:
        return []

    by_probability = sorted(scored, key=lambda row: (-row[1], row[0]))
    by_projection = sorted(scored, key=lambda row: (-row[2], row[0]))
    rank_probability = {gid: r for r, (gid, _, _) in enumerate(by_probability)}
    rank_projection = {gid: r for r, (gid, _, _) in enumerate(by_projection)}
    blended = sorted(
        scored,
        key=lambda row: (BLEND_LOGISTIC * rank_probability[row[0]]
                         + (1.0 - BLEND_LOGISTIC) * rank_projection[row[0]],
                         row[0]),
    )
    return [gid for gid, _, _ in blended]


def _single_input(directory):
    """The single .in file in a directory, or None."""
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return None
    for name in names:
        if name.endswith(".in"):
            return os.path.join(directory, name)
    return None


def main(argv):
    input_path = None
    output_dir = "/output"
    if len(argv) > 1:
        if os.path.isdir(argv[1]):
            input_path = _single_input(argv[1])
        elif os.path.isfile(argv[1]):
            input_path = argv[1]
    if len(argv) > 2:
        output_dir = argv[2]
    if input_path is None:
        input_path = _single_input("/input")
    if input_path is None:
        return 0

    with open(input_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    games = snapshot.get("games") or []

    picks = order_ids(games)[:week_picks(games)]

    stem = os.path.splitext(os.path.basename(input_path))[0]
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": picks}, handle)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
