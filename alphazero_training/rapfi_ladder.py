"""Measure what a larger search budget is worth to Rapfi, in Elo.

The student gauntlet plays a deliberately throttled Rapfi so that a run fits on
a laptop.  Anchoring the result to Rapfi's published Gomocup rating therefore
overstates the student, because that rating belongs to Rapfi at tournament
budget rather than to the configuration actually played.  This module plays one
Rapfi configuration against another on the same paired openings, which turns
that unknown into a measured correction.

Reports are written in the ``rapfi_distill`` game shape so ``elo`` reads them
without a special case; ``student_result`` is the challenger's score.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

try:
    from .benchmark_ddqk import generate_opening
    from .rapfi_adapter import RapfiAdapter
    from .rapfi_distill import BLACK, BOARD_SIZE, EMPTY, WHITE, is_win, other, replay_opening
except ImportError:  # pragma: no cover - direct script execution
    from benchmark_ddqk import generate_opening  # type: ignore[no-redef]
    from rapfi_adapter import RapfiAdapter  # type: ignore[no-redef]
    from rapfi_distill import (  # type: ignore[no-redef]
        BLACK, BOARD_SIZE, EMPTY, WHITE, is_win, other, replay_opening,
    )

_BASELINE: RapfiAdapter | None = None
_CHALLENGER: RapfiAdapter | None = None


def _worker_initialize(engine: str, timeout_turn_ms: int, threads: int, memory_mb: int,
                       baseline_nodes: int, challenger_nodes: int,
                       challenger_timeout_turn_ms: int) -> None:
    global _BASELINE, _CHALLENGER
    _BASELINE = RapfiAdapter(engine, timeout_turn_ms=timeout_turn_ms, max_nodes=baseline_nodes,
                             threads=threads, max_memory_mb=memory_mb)
    _CHALLENGER = RapfiAdapter(engine, timeout_turn_ms=challenger_timeout_turn_ms,
                               max_nodes=challenger_nodes, threads=threads,
                               max_memory_mb=memory_mb)


def _play_game(opening: list[tuple[int, int]], challenger_color: int,
               max_moves: int) -> dict:
    if _BASELINE is None or _CHALLENGER is None:
        raise RuntimeError("worker has not been initialized")
    board, player = replay_opening(opening)
    history = [[x, y, BLACK if ply % 2 == 0 else WHITE]
               for ply, (x, y) in enumerate(opening)]
    winner, termination, error = EMPTY, "truncated", None
    started = time.perf_counter()
    while len(history) < max_moves and np.any(board == EMPTY):
        engine = _CHALLENGER if player == challenger_color else _BASELINE
        try:
            x, y = (int(value) for value in engine.choose_move(history, player))
        except Exception as exc:
            error, termination = f"{type(exc).__name__}: {exc}", "engine_error"
            break
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE) or board[y, x] != EMPTY:
            error, termination = f"illegal move {(x, y)}", "engine_error"
            break
        board[y, x] = player
        history.append([x, y, player])
        if is_win(board, x, y, player):
            winner, termination = player, "win"
            break
        player = other(player)
    if termination == "truncated" and not np.any(board == EMPTY):
        termination = "draw"
    result = None
    if termination in ("win", "draw"):
        result = 1.0 if winner == challenger_color else 0.0 if winner else 0.5
    return {
        "student_color": challenger_color,
        "student_result": result,
        "winner": winner,
        "termination": termination,
        "error": error,
        "plies": len(history),
        "seconds": time.perf_counter() - started,
    }


def _worker_pair(pair_index: int, opening: list[tuple[int, int]], max_moves: int) -> list[dict]:
    games = []
    for challenger_color in (BLACK, WHITE):
        game = _play_game(opening, challenger_color, max_moves)
        game["pair_index"] = pair_index
        game["opening"] = [list(move) for move in opening]
        games.append(game)
    return games


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rapfi budget ladder")
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--opening-plies", type=int, default=6)
    parser.add_argument("--max-moves", type=int, default=BOARD_SIZE**2)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--timeout-turn-ms", type=int, default=300)
    parser.add_argument("--challenger-timeout-turn-ms", type=int, default=None)
    parser.add_argument("--baseline-nodes", type=int, default=100000)
    parser.add_argument("--challenger-nodes", type=int, default=1000000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pairs <= 0 or args.workers <= 0:
        raise ValueError("pairs and workers must be positive")
    if not args.engine.is_file():
        raise FileNotFoundError(f"Rapfi executable not found: {args.engine}")
    challenger_timeout = args.challenger_timeout_turn_ms or args.timeout_turn_ms
    rng = np.random.default_rng(args.seed)
    openings = [generate_opening(rng, args.opening_plies) for _ in range(args.pairs)]
    settings = {
        "engine": str(args.engine.resolve()),
        "threads": args.threads,
        "baseline": {"max_nodes": args.baseline_nodes, "timeout_turn_ms": args.timeout_turn_ms},
        "challenger": {"max_nodes": args.challenger_nodes,
                       "timeout_turn_ms": challenger_timeout},
        "opening_plies": args.opening_plies,
        "seed": args.seed,
    }
    print(f"Rapfi ladder: {args.pairs} pairs, "
          f"{args.baseline_nodes} nodes vs {args.challenger_nodes} nodes", flush=True)

    games: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=min(args.workers, args.pairs),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_initialize,
        initargs=(str(args.engine.resolve()), args.timeout_turn_ms, args.threads,
                  args.memory_mb, args.baseline_nodes, args.challenger_nodes,
                  challenger_timeout),
    ) as executor:
        futures = {executor.submit(_worker_pair, index, openings[index], args.max_moves): index
                   for index in range(args.pairs)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                games.extend(future.result())
            except Exception as exc:
                print(f"pair {index} failed: {type(exc).__name__}: {exc}", flush=True)
                continue
            scored = [g["student_result"] for g in games if g["student_result"] is not None]
            args.report.write_text(
                json.dumps({"settings": settings, "games": games}, indent=1), encoding="utf-8")
            print(f"pairs {len(games) // 2}/{args.pairs}  "
                  f"challenger score {sum(scored) / len(scored):.4f}", flush=True)
    print(f"report={args.report} games={len(games)}", flush=True)


if __name__ == "__main__":
    main()
