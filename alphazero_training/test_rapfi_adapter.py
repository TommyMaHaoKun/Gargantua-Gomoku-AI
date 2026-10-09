from __future__ import annotations

from pathlib import Path
import textwrap

import pytest

from alphazero_training.rapfi_adapter import (
    BLACK,
    WHITE,
    RapfiAdapter,
    RapfiProtocolError,
    RapfiTimeoutError,
)


def _write_fake_engine(path: Path, *, response: str = "move") -> Path:
    if response == "move":
        action = """
            occupied = {(int(row.split(',')[0]), int(row.split(',')[1])) for row in board}
            for y in range(19):
                for x in range(19):
                    if (x, y) not in occupied:
                        print(f"{x},{y}", flush=True)
                        break
                else:
                    continue
                break
        """
    elif response == "illegal":
        action = "print('0,0', flush=True)"
    else:
        action = "time.sleep(5)"
    path.write_text(
        textwrap.dedent(
            f"""
            import pathlib
            import sys
            import time

            log = pathlib.Path(__file__).with_suffix('.log')
            board = []
            in_board = False
            for raw in sys.stdin:
                line = raw.strip()
                with log.open('a', encoding='utf-8') as stream:
                    stream.write(line + '\\n')
                if line.startswith('START '):
                    print('MESSAGE fake engine ready', flush=True)
                    print('OK', flush=True)
                elif line == 'BOARD':
                    board = []
                    in_board = True
                elif in_board and line == 'DONE':
                    in_board = False
                    {textwrap.indent(textwrap.dedent(action).strip(), '                    ').lstrip()}
                elif in_board:
                    board.append(line)
                elif line == 'END':
                    break
            """
        ),
        encoding="utf-8",
    )
    return path


def _write_fake_analysis_engine(path: Path) -> Path:
    path.write_text(
        textwrap.dedent(
            """
            import pathlib
            import sys

            log = pathlib.Path(__file__).with_suffix('.log')
            board = []
            board_command = None
            for raw in sys.stdin:
                line = raw.strip()
                with log.open('a', encoding='utf-8') as stream:
                    stream.write(line + '\\n')
                if line.startswith('START '):
                    print('OK', flush=True)
                elif line in {'BOARD', 'YXBOARD'}:
                    board = []
                    board_command = line
                elif board_command and line == 'DONE':
                    command = board_command
                    board_command = None
                    if command == 'BOARD':
                        print('0,0', flush=True)
                elif board_command:
                    board.append(line)
                elif line == 'YXNBEST 2':
                    for depth, rows in [
                        (5, [(0, 10, 0.51, '5,5 5,6'), (1, 8, 0.50, '6,5 6,6')]),
                        (7, [(0, 300, 0.80, '6,6 7,7'), (1, 250, 0.75, '7,6 8,7')]),
                    ]:
                        for rank, value, win_rate, pv in rows:
                            print(f'INFO PV {rank}', flush=True)
                            print('INFO NUMPV 2', flush=True)
                            print(f'INFO DEPTH {depth}', flush=True)
                            print(f'INFO SELDEPTH {depth + 2}', flush=True)
                            print(f'INFO NODES {100 + rank}', flush=True)
                            print('INFO TOTALNODES 999', flush=True)
                            print('INFO TOTALTIME 25', flush=True)
                            print(f'INFO EVAL {value}', flush=True)
                            print(f'INFO WINRATE {win_rate}', flush=True)
                            print(f'INFO BESTLINE {pv}', flush=True)
                            print('INFO PV DONE', flush=True)
                    for rank, value, win_rate, pv in [
                        (0, 330, 0.82, '6,6 7,7'),
                        (1, 260, 0.76, '7,6 8,7'),
                    ]:
                        print(f'INFO PV {rank}', flush=True)
                        print('INFO NUMPV 2', flush=True)
                        print('INFO SELDEPTH 10', flush=True)
                        print('INFO TOTALNODES 1200', flush=True)
                        print(f'INFO EVAL {value}', flush=True)
                        print(f'INFO WINRATE {win_rate}', flush=True)
                        print(f'INFO BESTLINE {pv}', flush=True)
                        print('INFO PV DONE', flush=True)
                    print('6,6', flush=True)
                elif line == 'END':
                    break
            """
        ),
        encoding="utf-8",
    )
    return path


def test_adapter_maps_black_white_to_self_opponent(tmp_path: Path) -> None:
    engine = _write_fake_engine(tmp_path / "fake_rapfi.py")
    with RapfiAdapter(engine, response_timeout_s=2) as adapter:
        # Two plies mean black is next.  Relative Piskvork flags must identify
        # black as SELF even though white made the latest move.
        assert adapter.choose_move([[9, 9, BLACK], [8, 9, WHITE]], BLACK) == (0, 0)
        assert "fake engine ready" in adapter.messages[0]

    log = engine.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    board_index = log.index("BOARD")
    assert log[board_index + 1 : board_index + 4] == ["9,9,1", "8,9,2", "DONE"]
    assert "INFO RULE 0" in log


def test_adapter_maps_white_as_self(tmp_path: Path) -> None:
    engine = _write_fake_engine(tmp_path / "fake_rapfi.py")
    with RapfiAdapter(engine, response_timeout_s=2) as adapter:
        assert adapter.choose_move([[9, 9, BLACK]], WHITE) == (0, 0)
    log = engine.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    board_index = log.index("BOARD")
    assert log[board_index + 1 : board_index + 3] == ["9,9,2", "DONE"]


def test_adapter_rejects_turn_mismatch_and_illegal_engine_move(tmp_path: Path) -> None:
    engine = _write_fake_engine(tmp_path / "illegal_rapfi.py", response="illegal")
    with RapfiAdapter(engine, response_timeout_s=2) as adapter:
        with pytest.raises(ValueError, match="to move"):
            adapter.choose_move([], WHITE)
        with pytest.raises(RapfiProtocolError, match="occupied"):
            adapter.choose_move([[0, 0, BLACK]], WHITE)


def test_adapter_enforces_hard_timeout(tmp_path: Path) -> None:
    engine = _write_fake_engine(tmp_path / "slow_rapfi.py", response="timeout")
    with RapfiAdapter(engine, response_timeout_s=0.1) as adapter:
        with pytest.raises(RapfiTimeoutError, match="timed out"):
            adapter.choose_move([], BLACK)


def test_adapter_returns_deepest_complete_multipv_block(tmp_path: Path) -> None:
    engine = _write_fake_analysis_engine(tmp_path / "fake_analysis.py")
    with RapfiAdapter(engine, response_timeout_s=2) as adapter:
        result = adapter.analyze_top_moves([], BLACK, top_k=2)
        assert result.best_move == (6, 6)
        assert result.completed_depth == 7
        assert [line.move for line in result.lines] == [(6, 6), (7, 6)]
        assert [line.depth for line in result.lines] == [None, None]
        assert result.lines[0].evaluation == 330
        assert result.lines[0].win_rate == pytest.approx(0.82)
        assert result.lines[0].pv == ((6, 6), (7, 7))

        # SHOW_DETAIL is reset and no INFO lines leak into normal play.
        assert adapter.choose_move([], BLACK) == (0, 0)

    log = engine.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    assert "INFO SHOW_DETAIL 2" in log
    assert "YXBOARD" in log
    assert "YXNBEST 2" in log
    assert "INFO SHOW_DETAIL 0" in log
