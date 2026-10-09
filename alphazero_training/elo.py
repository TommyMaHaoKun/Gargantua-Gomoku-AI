"""Turn paired-opening match results into Elo differences with intervals.

Games produced by ``rapfi_distill`` come in colour-swapped pairs on a shared
opening, so the two games of a pair are not independent samples.  The interval
here therefore resamples whole pairs rather than single games.  Colour splits
are frequently degenerate on 19x19 freestyle -- white scores near zero -- so
those carry an exact binomial bound instead of a point estimate that would sit
at negative infinity.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

LOGISTIC_SCALE = 400.0
BLACK = 1
WHITE = 2


def expected_score(difference: float) -> float:
    """Score the logistic Elo model predicts for a rating difference."""
    return 1.0 / (1.0 + 10.0 ** (-difference / LOGISTIC_SCALE))


def elo_difference(score: float) -> float:
    """Rating difference implied by a score, infinite at a perfect result."""
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score {score} is outside [0, 1]")
    if score == 0.0:
        return -math.inf
    if score == 1.0:
        return math.inf
    return LOGISTIC_SCALE * math.log10(score / (1.0 - score))


def _log_binomial_pmf(wins: int, games: int, probability: float) -> float:
    if probability <= 0.0:
        return 0.0 if wins == 0 else -math.inf
    if probability >= 1.0:
        return 0.0 if wins == games else -math.inf
    coefficient = math.lgamma(games + 1) - math.lgamma(wins + 1) - math.lgamma(games - wins + 1)
    return coefficient + wins * math.log(probability) + (games - wins) * math.log1p(-probability)


def _tail(wins: int, games: int, probability: float, upper: bool) -> float:
    span = range(wins, games + 1) if upper else range(0, wins + 1)
    return sum(math.exp(_log_binomial_pmf(k, games, probability)) for k in span)


def _bisect(target: float, games: int, wins: int, upper: bool) -> float:
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = (low + high) / 2.0
        if (_tail(wins, games, middle, upper) > target) == upper:
            high = middle
        else:
            low = middle
    return (low + high) / 2.0


def binomial_interval(wins: int, games: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson interval for a drawless win count."""
    if games <= 0 or not 0 <= wins <= games:
        raise ValueError(f"{wins} wins is not a valid count for {games} games")
    lower = 0.0 if wins == 0 else _bisect(alpha / 2.0, games, wins, True)
    upper = 1.0 if wins == games else _bisect(alpha / 2.0, games, wins, False)
    return lower, upper


def bootstrap_interval(values: list[float], resamples: int = 20000, alpha: float = 0.05,
                       seed: int = 20260913) -> tuple[float, float]:
    """Percentile bootstrap of the mean, resampling whole observations."""
    if not values:
        raise ValueError("bootstrap needs at least one observation")
    rng = random.Random(seed)
    count = len(values)
    means = sorted(sum(rng.choices(values, k=count)) / count for _ in range(resamples))
    low = means[max(0, math.floor(alpha / 2.0 * resamples) - 1)]
    high = means[min(resamples - 1, math.ceil((1.0 - alpha / 2.0) * resamples) - 1)]
    return low, high


def pair_scores(games: list[dict]) -> list[float]:
    """Mean score of each colour-swapped pair, keeping only complete pairs."""
    grouped: dict[object, list[float]] = defaultdict(list)
    for game in games:
        if game.get("student_result") is None:
            continue
        grouped[game["pair_index"]].append(float(game["student_result"]))
    return [sum(scores) / len(scores)
            for _, scores in sorted(grouped.items()) if len(scores) == 2]


def summarize(games: list[dict], alpha: float = 0.05, resamples: int = 20000,
              seed: int = 20260913, opponent_elo: float | None = None) -> dict:
    """Score, Elo and interval for the match overall and for each colour."""
    scored = [game for game in games if game.get("student_result") is not None]
    if not scored:
        raise ValueError("no scored games")
    results = [float(game["student_result"]) for game in scored]
    score = sum(results) / len(results)
    pairs = pair_scores(scored)
    report: dict = {
        "games": len(scored),
        "complete_pairs": len(pairs),
        "wins": sum(1 for result in results if result == 1.0),
        "draws": sum(1 for result in results if result == 0.5),
        "losses": sum(1 for result in results if result == 0.0),
        "score": score,
        "elo": elo_difference(score),
    }
    if pairs:
        low, high = bootstrap_interval(pairs, resamples, alpha, seed)
        report["pair_score_interval"] = [low, high]
        report["elo_interval"] = [elo_difference(low), elo_difference(high)]
        report["interval_method"] = "paired percentile bootstrap over complete pairs"
    for colour, name in ((BLACK, "black"), (WHITE, "white")):
        subset = [float(game["student_result"]) for game in scored
                  if game.get("student_color") == colour]
        if not subset:
            continue
        entry: dict = {"games": len(subset), "score": sum(subset) / len(subset)}
        entry["elo"] = elo_difference(entry["score"])
        if all(result in (0.0, 1.0) for result in subset):
            low, high = binomial_interval(int(sum(subset)), len(subset), alpha)
            entry["score_interval"] = [low, high]
            entry["elo_interval"] = [elo_difference(low), elo_difference(high)]
            entry["interval_method"] = "Clopper-Pearson on independent games"
        report[name] = entry
    if opponent_elo is not None:
        report["opponent_elo"] = opponent_elo
        report["anchored_elo"] = opponent_elo + report["elo"]
        if "elo_interval" in report:
            report["anchored_elo_interval"] = [opponent_elo + bound
                                               for bound in report["elo_interval"]]
    return report


def _format(value: float) -> str:
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    return f"{value:+.1f}"


def render(report: dict) -> str:
    lines = [
        f"games {report['games']}  pairs {report['complete_pairs']}  "
        f"+{report['wins']} ={report['draws']} -{report['losses']}",
        f"score {report['score']:.4f}   Elo {_format(report['elo'])}",
    ]
    if "elo_interval" in report:
        low, high = report["elo_interval"]
        lines.append(f"95% {_format(low)} .. {_format(high)}   ({report['interval_method']})")
    for name in ("black", "white"):
        entry = report.get(name)
        if not entry:
            continue
        line = (f"{name:<6}{entry['games']:>5} games   score {entry['score']:.4f}"
                f"   Elo {_format(entry['elo'])}")
        if "elo_interval" in entry:
            low, high = entry["elo_interval"]
            line += f"   [{_format(low)} .. {_format(high)}]"
        lines.append(line)
    if "anchored_elo" in report:
        line = f"anchored to {report['opponent_elo']:.0f}: {report['anchored_elo']:.0f}"
        if "anchored_elo_interval" in report:
            low, high = report["anchored_elo_interval"]
            line += f"   [{low:.0f} .. {high:.0f}]"
        lines.append(line)
    return "\n".join(lines)


def _counts_to_games(wins: int, draws: int, losses: int) -> list[dict]:
    outcomes = [1.0] * wins + [0.5] * draws + [0.0] * losses
    return [{"pair_index": index, "student_color": BLACK, "student_result": outcome}
            for index, outcome in enumerate(outcomes)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Elo difference from match results")
    parser.add_argument("report", type=Path, nargs="?", help="games.json from rapfi_distill")
    parser.add_argument("--wins", type=int, help="score counts instead of a report")
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--losses", type=int, default=0)
    parser.add_argument("--opponent-elo", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.wins is not None:
        games = _counts_to_games(args.wins, args.draws, args.losses)
    elif args.report is not None:
        payload = json.loads(args.report.read_text(encoding="utf-8"))
        games = payload["games"] if isinstance(payload, dict) else payload
    else:
        raise SystemExit("give a report path or --wins/--losses")
    report = summarize(games, args.alpha, args.resamples, args.seed, args.opponent_elo)
    print(render(report))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
