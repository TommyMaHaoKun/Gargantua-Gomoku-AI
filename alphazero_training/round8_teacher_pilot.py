"""Build a resumable high-regret Rapfi MultiPV teacher corpus for Round 8.

The collector samples positions from authenticated historical Rapfi match
reports, prioritises student losses and teacher disagreements, and queries a
deeper Rapfi MultiPV search.  Every successful position is committed as an
atomic, content-addressed shard, so pause, stop, SSH loss, or process failure
cannot discard already completed work.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable

try:
    from .rapfi_adapter import BLACK, WHITE, RapfiAdapter
    from .training_audit import TrainingAudit, add_audit_arguments
except ImportError:  # pragma: no cover - direct script execution
    from rapfi_adapter import BLACK, WHITE, RapfiAdapter
    from training_audit import TrainingAudit, add_audit_arguments


BOARD_SIZE = 19
SCHEMA_VERSION = 1
CATEGORY_QUOTAS = {
    "loss_disagreement": 0.40,
    "disagreement": 0.25,
    "loss_agreement": 0.20,
    "other": 0.15,
}


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: object) -> None:
    _atomic_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


def _atomic_jsonl(path: Path, rows: Iterable[object]) -> None:
    data = b"".join(_canonical_bytes(row) + b"\n" for row in rows)
    _atomic_bytes(path, data)


def _normalize_player(value: int) -> int:
    player = int(value)
    if player == BLACK:
        return BLACK
    if player in (WHITE, -1):
        return WHITE
    raise ValueError(f"invalid player {value!r}")


def _position_id(history: list[list[int]], player: int) -> str:
    return canonical_sha256({"board_size": BOARD_SIZE, "history": history, "player": player})


def _validate_history(history: list[list[int]], player: int) -> None:
    expected = BLACK
    occupied: set[tuple[int, int]] = set()
    for ply, raw in enumerate(history):
        if len(raw) != 3:
            raise ValueError(f"history ply {ply} must contain x,y,player")
        x, y, stone = int(raw[0]), int(raw[1]), _normalize_player(int(raw[2]))
        if stone != expected:
            raise ValueError(f"history ply {ply} has player {stone}, expected {expected}")
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
            raise ValueError(f"history ply {ply} is outside the board")
        if (x, y) in occupied:
            raise ValueError(f"history ply {ply} repeats {(x, y)}")
        occupied.add((x, y))
        expected = WHITE if expected == BLACK else BLACK
    if expected != player:
        raise ValueError(f"history implies player {expected} to move, not {player}")


def _candidate(
    *,
    history: list[list[int]],
    player: int,
    category: str,
    priority: float,
    source: dict[str, Any],
    student_move: list[int] | None,
    old_teacher_move: list[int] | None,
) -> dict[str, Any]:
    player = _normalize_player(player)
    _validate_history(history, player)
    position_id = _position_id(history, player)
    return {
        "schema_version": SCHEMA_VERSION,
        "position_id": position_id,
        "category": category,
        "priority": float(priority),
        "history": history,
        "player": player,
        "student_move": student_move,
        "old_teacher_move": old_teacher_move,
        "source": source,
    }


def _report_candidates(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("games"), list):
        raise ValueError(f"not a Rapfi games report: {path}")
    if payload.get("complete") is not True:
        raise ValueError(f"source report is incomplete: {path}")

    report_file_sha = sha256_file(path)
    report_inner_sha = payload.get("report_sha256")
    output: list[dict[str, Any]] = []
    for game_index, game in enumerate(payload["games"]):
        if not isinstance(game, dict) or game.get("error"):
            continue
        moves = game.get("moves")
        if not isinstance(moves, list):
            continue
        try:
            student_result = float(game.get("student_result", 0))
        except (TypeError, ValueError):
            student_result = 0.0
        try:
            winner = int(game.get("winner", 0))
            student_color = _normalize_player(int(game.get("student_color", 0)))
        except (TypeError, ValueError):
            winner, student_color = 0, 0
        # Historical reports use both {-1, 0, 1} and {0, 1} result encodings.
        # The explicit winner/color pair is authoritative whenever available.
        if winner in (1, 2) and student_color in (1, 2):
            student_lost = winner != student_color
        else:
            student_lost = student_result < 0
        history: list[list[int]] = []
        for move in moves:
            if not isinstance(move, dict):
                break
            player = _normalize_player(int(move["player"]))
            x, y = int(move["x"]), int(move["y"])
            source_kind = str(move.get("source", ""))
            teacher_x, teacher_y = move.get("teacher_x"), move.get("teacher_y")
            if source_kind == "student" and teacher_x is not None and teacher_y is not None:
                disagreed = bool(move.get("student_disagreed")) or (x, y) != (
                    int(teacher_x),
                    int(teacher_y),
                )
                if student_lost and disagreed:
                    category, priority = "loss_disagreement", 4.0
                elif disagreed:
                    category, priority = "disagreement", 3.0
                elif student_lost:
                    category, priority = "loss_agreement", 2.0
                else:
                    category, priority = "other", 1.0
                output.append(
                    _candidate(
                        history=[row[:] for row in history],
                        player=player,
                        category=category,
                        priority=priority,
                        source={
                            "kind": "rapfi_match_report",
                            "path": str(path.resolve()),
                            "file_sha256": report_file_sha,
                            "report_sha256": report_inner_sha,
                            "game_index": game_index,
                            "pair_index": game.get("pair_index"),
                            "record_sha256": game.get("record_sha256"),
                            "ply": move.get("ply"),
                            "student_result": student_result,
                            "student_lost": student_lost,
                            "student_color": student_color,
                            "winner": winner,
                            "decision_reason": move.get("decision_reason"),
                        },
                        student_move=[x, y],
                        old_teacher_move=[int(teacher_x), int(teacher_y)],
                    )
                )
            history.append([x, y, player])
    return output


def _transform_xy(x: int, y: int, symmetry: int) -> tuple[int, int]:
    limit = BOARD_SIZE - 1
    if symmetry >= 4:
        x = limit - x
        symmetry -= 4
    for _ in range(symmetry):
        x, y = limit - y, x
    return x, y


def _focus_candidates(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    task = payload.get("branch", {}).get("task", {})
    history_raw = task.get("history_before")
    if not isinstance(history_raw, list):
        raise ValueError(f"focus report has no branch.task.history_before: {path}")
    player = _normalize_player(int(task["player"]))
    teacher = [int(task["teacher_x"]), int(task["teacher_y"])]
    mistake = [int(task["mistake_x"]), int(task["mistake_y"])]
    file_sha = sha256_file(path)
    output: list[dict[str, Any]] = []
    for symmetry in range(8):
        history = []
        for raw in history_raw:
            x, y = _transform_xy(int(raw[0]), int(raw[1]), symmetry)
            history.append([x, y, _normalize_player(int(raw[2]))])
        tx, ty = _transform_xy(teacher[0], teacher[1], symmetry)
        mx, my = _transform_xy(mistake[0], mistake[1], symmetry)
        output.append(
            _candidate(
                history=history,
                player=player,
                category="focus",
                priority=100.0,
                source={
                    "kind": "focus_counterfactual",
                    "path": str(path.resolve()),
                    "file_sha256": file_sha,
                    "report_sha256": payload.get("report_sha256"),
                    "symmetry": symmetry,
                },
                student_move=[mx, my],
                old_teacher_move=[tx, ty],
            )
        )
    return output


def select_side_balanced(rows, count, white_fraction, seed):
    if count <= 0 or not 0 <= white_fraction <= 1:
        raise ValueError("Invalid balanced selection count or fraction")
    rng = random.Random(seed)
    selected = []
    white_count = round(count * white_fraction)
    for side, wanted in ((WHITE, white_count), (BLACK, count - white_count)):
        available = sorted((row for row in rows if row["player"] == side), key=lambda row: row["position_id"])
        if len(available) < wanted:
            raise ValueError(f"side {side} has {len(available)} unique positions, need {wanted}")
        rng.shuffle(available)
        groups = {}
        for row in available:
            source = row["source"]
            key = (str(source.get("report_sha256")), source.get("game_id") if source.get("kind") == "selfplay_replay" else source.get("pair_index"))
            groups.setdefault(key, []).append(row)
        keys = sorted(groups, key=str)
        rng.shuffle(keys)
        taken = 0
        while taken < wanted:
            for key in keys:
                if groups[key] and taken < wanted:
                    selected.append(groups[key].pop())
                    taken += 1
    rng.shuffle(selected)
    return selected


def select_positions(
    source_reports: list[Path],
    focus_reports: list[Path],
    *,
    count: int,
    seed: int,
    white_fraction: float | None = None,
    max_history_plies: int | None = None,
    replay_positions: list[Path] | None = None,
) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("position count must be positive")
    deduplicated: dict[str, dict[str, Any]] = {}
    for path in focus_reports:
        for row in _focus_candidates(path):
            deduplicated[row["position_id"]] = row
    focus_ids = {
        position_id
        for position_id, row in deduplicated.items()
        if row["category"] == "focus"
    }
    if replay_positions:
        from .replay_teacher_positions import load_candidates
        for path in replay_positions:
            for row in load_candidates(path):
                deduplicated.setdefault(row["position_id"], row)
    for path in source_reports:
        for row in _report_candidates(path):
            previous = deduplicated.get(row["position_id"])
            if previous is None or row["priority"] > previous["priority"]:
                deduplicated[row["position_id"]] = row

    if max_history_plies is not None:
        if max_history_plies < 0:
            raise ValueError("max history plies must be non-negative")
        deduplicated = {key: row for key, row in deduplicated.items() if len(row["history"]) <= max_history_plies}
        focus_ids &= deduplicated.keys()
    if white_fraction is not None:
        if focus_ids:
            raise ValueError("side-balanced selection cannot be mixed with mandatory focus reports")
        return select_side_balanced(list(deduplicated.values()), count, white_fraction, seed)
    if len(deduplicated) < count:
        raise ValueError(
            f"only {len(deduplicated)} unique candidate positions are available, need {count}"
        )

    rng = random.Random(seed)
    selected = [deduplicated[position_id] for position_id in sorted(focus_ids)]
    remaining_slots = count - len(selected)
    if remaining_slots < 0:
        return selected[:count]

    pools: dict[str, list[dict[str, Any]]] = {name: [] for name in CATEGORY_QUOTAS}
    for row in deduplicated.values():
        if row["position_id"] not in focus_ids:
            pools[row["category"]].append(row)
    for pool in pools.values():
        pool.sort(key=lambda row: row["position_id"])
        rng.shuffle(pool)

    selected_ids = set(focus_ids)
    for index, (category, quota) in enumerate(CATEGORY_QUOTAS.items()):
        desired = (
            remaining_slots - sum(1 for row in selected if row["category"] != "focus")
            if index == len(CATEGORY_QUOTAS) - 1
            else round(remaining_slots * quota)
        )
        taken = 0
        for row in pools[category]:
            if taken >= desired:
                break
            if row["position_id"] not in selected_ids:
                selected.append(row)
                selected_ids.add(row["position_id"])
                taken += 1

    if len(selected) < count:
        leftovers = [
            row for row in deduplicated.values() if row["position_id"] not in selected_ids
        ]
        leftovers.sort(key=lambda row: (-float(row["priority"]), row["position_id"]))
        rng.shuffle(leftovers)
        selected.extend(leftovers[: count - len(selected)])
    return selected[:count]


_WORKER_ADAPTER: RapfiAdapter | None = None
_WORKER_CONFIG: dict[str, Any] = {}


def _close_worker() -> None:
    global _WORKER_ADAPTER
    if _WORKER_ADAPTER is not None:
        _WORKER_ADAPTER.close(force=True)
        _WORKER_ADAPTER = None


def _start_worker() -> None:
    global _WORKER_ADAPTER
    _WORKER_ADAPTER = RapfiAdapter(
        _WORKER_CONFIG["engine"],
        timeout_turn_ms=_WORKER_CONFIG["timeout_turn_ms"],
        max_nodes=_WORKER_CONFIG["max_nodes"],
        threads=_WORKER_CONFIG["engine_threads"],
        max_memory_mb=_WORKER_CONFIG["engine_memory_mb"],
        response_timeout_s=_WORKER_CONFIG["response_timeout_s"],
    )


def _worker_initialize(config: dict[str, Any]) -> None:
    global _WORKER_CONFIG
    _WORKER_CONFIG = dict(config)
    _start_worker()
    atexit.register(_close_worker)


def _worker_analyze(row: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_ADAPTER
    started = time.perf_counter()
    errors: list[str] = []
    for attempt in range(1, int(_WORKER_CONFIG["retries"]) + 2):
        try:
            if _WORKER_ADAPTER is None:
                _start_worker()
            assert _WORKER_ADAPTER is not None
            result = _WORKER_ADAPTER.analyze_top_moves(
                row["history"], row["player"], top_k=_WORKER_CONFIG["top_k"]
            )
            return {
                **row,
                "analysis": {
                    "best_move": list(result.best_move),
                    "requested_top_k": result.requested_top_k,
                    "completed_depth": result.completed_depth,
                    "lines": [asdict(line) for line in result.lines],
                    "seconds": time.perf_counter() - started,
                    "attempts": attempt,
                },
            }
        except Exception as error:  # worker boundary records exact failures
            errors.append(f"{type(error).__name__}: {error}")
            _close_worker()
    raise RuntimeError(" | ".join(errors[-3:]))


def _shard_path(directory: Path, position_id: str) -> Path:
    return directory / position_id[:2] / f"{position_id}.json"


def _authenticate_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = dict(row)
    payload["record_sha256"] = canonical_sha256(payload)
    return payload


def _load_shard(path: Path, expected_position_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    record_sha = payload.pop("record_sha256", None)
    if payload.get("position_id") != expected_position_id:
        raise ValueError(f"shard position mismatch: {path}")
    if canonical_sha256(payload) != record_sha:
        raise ValueError(f"shard hash mismatch: {path}")
    payload["record_sha256"] = record_sha
    return payload


def _summarize(rows: list[dict[str, Any]], requested: int) -> dict[str, Any]:
    category_counts: dict[str, int] = {}
    depths: list[int] = []
    lines_returned: list[int] = []
    seconds: list[float] = []
    student_agreements = 0
    old_teacher_agreements = 0
    for row in rows:
        category = str(row["category"])
        category_counts[category] = category_counts.get(category, 0) + 1
        analysis = row["analysis"]
        lines = analysis.get("lines", [])
        lines_returned.append(len(lines))
        seconds.append(float(analysis.get("seconds", 0.0)))
        completed_depth = analysis.get("completed_depth")
        if completed_depth is not None:
            depths.append(int(completed_depth))
        elif lines and lines[0].get("depth") is not None:
            depths.append(int(lines[0]["depth"]))
        best = analysis.get("best_move")
        if best == row.get("student_move"):
            student_agreements += 1
        if best == row.get("old_teacher_move"):
            old_teacher_agreements += 1

    def percentile(values: list[float] | list[int], fraction: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return float(ordered[round((len(ordered) - 1) * fraction)])

    completed = len(rows)
    return {
        "schema_version": SCHEMA_VERSION,
        "requested_positions": requested,
        "completed_positions": completed,
        "category_counts": category_counts,
        "multipv_coverage": sum(value > 1 for value in lines_returned) / completed
        if completed
        else 0.0,
        "mean_lines_returned": sum(lines_returned) / completed if completed else 0.0,
        "depth_p50": percentile(depths, 0.50),
        "depth_p10": percentile(depths, 0.10),
        "seconds_p50": percentile(seconds, 0.50),
        "seconds_p90": percentile(seconds, 0.90),
        "student_best_move_agreement": student_agreements / completed if completed else 0.0,
        "old_teacher_best_move_agreement": old_teacher_agreements / completed
        if completed
        else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, action="append", default=[])
    parser.add_argument("--replay-positions", type=Path, action="append", default=[])
    parser.add_argument("--focus-report", type=Path, action="append", default=[])
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=10_000)
    parser.add_argument("--selection-white-fraction", type=float)
    parser.add_argument("--max-history-plies", type=int)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--timeout-turn-ms", type=int, default=1_000)
    parser.add_argument("--max-nodes", type=int, default=500_000)
    parser.add_argument("--engine-threads", type=int, default=1)
    parser.add_argument("--engine-memory-mb", type=int, default=512)
    parser.add_argument("--response-timeout-s", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=2)
    add_audit_arguments(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers <= 0 or args.top_k <= 0 or args.positions <= 0:
        raise ValueError("positions, top-k, and workers must be positive")
    if not args.source_report and not args.replay_positions:
        raise ValueError("A training report or authenticated replay prefix archive is required")
    for path in [*args.source_report, *args.replay_positions, *args.focus_report, args.engine, args.checkpoint]:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = output_dir / "shards"
    selected_path = output_dir / "selected_positions.jsonl"
    manifest_path = output_dir / "manifest.json"
    errors_path = output_dir / "errors.jsonl"
    labels_path = output_dir / "teacher_labels.jsonl"
    summary_path = output_dir / "summary.json"
    complete_path = output_dir / "PILOT_COMPLETE.json"

    signature = {
        "schema_version": SCHEMA_VERSION,
        "source_reports": [
            {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for path in args.source_report
        ],
        "focus_reports": [
            {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for path in args.focus_report
        ],
        "engine": str(args.engine.resolve()),
        "engine_sha256": sha256_file(args.engine),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "positions": args.positions,
        "top_k": args.top_k,
        "seed": args.seed,
        "timeout_turn_ms": args.timeout_turn_ms,
        "max_nodes": args.max_nodes,
        "engine_threads": args.engine_threads,
        "engine_memory_mb": args.engine_memory_mb,
    }
    if args.replay_positions:
        signature["replay_positions"] = [{"path":str(p.resolve()),"sha256":sha256_file(p)} for p in args.replay_positions]
    if args.selection_white_fraction is not None or args.max_history_plies is not None:
        signature["selection_white_fraction"] = args.selection_white_fraction
        signature["max_history_plies"] = args.max_history_plies
    signature_sha = canonical_sha256(signature)
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("signature_sha256") != signature_sha:
            raise ValueError("existing Round8 pilot manifest has a different signature")

    selected = select_positions(
        args.source_report,
        args.focus_report,
        count=args.positions,
        seed=args.seed,
        white_fraction=args.selection_white_fraction,
        max_history_plies=args.max_history_plies,
        replay_positions=args.replay_positions,
    )
    selected_sha = canonical_sha256(selected)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "round8_rapfi_multipv_teacher_pilot",
        "signature": signature,
        "signature_sha256": signature_sha,
        "selected_positions_sha256": selected_sha,
        "selected_positions": len(selected),
    }
    _atomic_jsonl(selected_path, selected)
    manifest["selected_positions_file_sha256"] = sha256_file(selected_path)
    _atomic_json(manifest_path, manifest)

    audit = TrainingAudit.from_namespace(
        args,
        trainer="round8_teacher_pilot",
        config={**signature, "output_dir": str(output_dir)},
    )
    audit.record_artifact(manifest_path, role="input_manifest")
    audit.record_artifact(selected_path, role="selected_positions")

    completed: dict[str, dict[str, Any]] = {}
    remaining: list[dict[str, Any]] = []
    for row in selected:
        path = _shard_path(shard_dir, row["position_id"])
        if path.is_file():
            completed[row["position_id"]] = _load_shard(path, row["position_id"])
        else:
            remaining.append(row)
    audit.event(
        "resume",
        {"completed": len(completed), "remaining": len(remaining)},
        force=True,
    )
    print(f"Round8 teacher pilot: {len(completed)}/{len(selected)} positions resumed")

    worker_config = {
        "engine": str(args.engine.resolve()),
        "timeout_turn_ms": args.timeout_turn_ms,
        "max_nodes": args.max_nodes,
        "engine_threads": args.engine_threads,
        "engine_memory_mb": args.engine_memory_mb,
        "response_timeout_s": args.response_timeout_s,
        "top_k": args.top_k,
        "retries": args.retries,
    }
    failures: list[dict[str, Any]] = []
    stopped = False
    iterator = iter(remaining)
    futures: dict[Future[dict[str, Any]], dict[str, Any]] = {}

    try:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_initialize,
            initargs=(worker_config,),
        ) as executor:
            def schedule() -> None:
                while len(futures) < args.workers * 2:
                    try:
                        row = next(iterator)
                    except StopIteration:
                        break
                    futures[executor.submit(_worker_analyze, row)] = row

            schedule()
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    row = futures.pop(future)
                    try:
                        result = _authenticate_row(future.result())
                        path = _shard_path(shard_dir, result["position_id"])
                        _atomic_json(path, result)
                        completed[result["position_id"]] = result
                    except Exception as error:
                        failure = {
                            "position_id": row["position_id"],
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                        failures.append(failure)
                        audit.event("sample_failed", failure, force=True)

                count = len(completed)
                if audit.should_log_metric(count):
                    audit.event(
                        "metric",
                        {
                            "completed": count,
                            "requested": len(selected),
                            "failures": len(failures),
                        },
                    )
                    print(f"completed={count}/{len(selected)} failures={len(failures)}")
                if audit.check_control():
                    stopped = True
                    for future in futures:
                        future.cancel()
                    break
                schedule()
    except KeyboardInterrupt:
        stopped = True
        audit.event("control", {"state": "keyboard_interrupt"}, force=True)

    if failures:
        _atomic_jsonl(errors_path, failures)
        audit.record_artifact(errors_path, role="sample_errors")

    ordered_rows = [
        completed[row["position_id"]]
        for row in selected
        if row["position_id"] in completed
    ]
    _atomic_jsonl(labels_path, ordered_rows)
    summary = _summarize(ordered_rows, len(selected))
    summary.update(
        {
            "failed_positions": len(failures),
            "stopped": stopped,
            "manifest_sha256": sha256_file(manifest_path),
            "labels_sha256": sha256_file(labels_path),
        }
    )
    _atomic_json(summary_path, summary)
    audit.record_artifact(labels_path, role="teacher_labels")
    audit.record_artifact(summary_path, role="quality_summary")

    complete = len(ordered_rows) == len(selected) and not failures and not stopped
    if complete:
        marker = {
            "schema_version": SCHEMA_VERSION,
            "complete": True,
            "summary": summary,
            "summary_sha256": sha256_file(summary_path),
        }
        marker["marker_sha256"] = canonical_sha256(marker)
        _atomic_json(complete_path, marker)
        audit.record_artifact(complete_path, role="completion_marker")
        audit.finish("completed", summary)
        print(f"Round8 teacher pilot complete: {complete_path}")
        return 0

    audit.finish("stopped" if stopped else "failed", summary)
    print(
        f"Round8 teacher pilot incomplete: completed={len(ordered_rows)} "
        f"failures={len(failures)} stopped={stopped}"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
