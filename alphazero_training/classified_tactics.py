"""Rule-verified, multi-answer freestyle curriculum labels; never infer a game result from defense."""
from .tactical_solver import (
    FreestyleBoard, forced_win_in_three_actions,
    defenses_against_forced_win_in_three, solve_vcf, solve_vct,
    SolveLimits, ThreatSolveLimits, SolveStatus,
)


def scan_wins(board, player):
    """Independent coordinate scanner, separate from the oracle's bitboard implementation."""
    n = board.size
    found = []
    for a, stone in enumerate(board.cells):
        if stone:
            continue
        y, x = divmod(a, n)
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            count = 1
            for sign in (-1, 1):
                xx, yy = x + sign * dx, y + sign * dy
                while 0 <= xx < n and 0 <= yy < n and board.cells[yy*n+xx] == player:
                    count += 1
                    xx += sign * dx
                    yy += sign * dy
            if count >= 5:
                found.append(a)
                break
    return tuple(found)


def classify(cells, player, size=19, deep=False):
    b = FreestyleBoard(tuple(cells), size)
    if b.has_five(1) or b.has_five(-1):
        return dict(category='terminal_rejected', trainable=False, actions=[])
    own, enemy = b.winning_actions(player), b.winning_actions(-player)
    assert own == scan_wins(b, player) and enemy == scan_wins(b, -player), 'Independent rule disagreement'
    result = dict(actions=[], trainable=False, value=None, answer_scope='unknown')
    if own:
        return dict(category='win_now', actions=list(own), trainable=True, value=1,
                    answer_scope='all_immediate_wins', verification='bitboard_and_coordinate_scan')
    if enemy:
        if len(enemy) == 1:
            return dict(category='block_now', actions=list(enemy), trainable=True, value=None,
                        answer_scope='all_moves_avoiding_immediate_loss', verification='exhaustive_immediate_threats')
        return dict(result, category='unavoidable_immediate_loss', value=-1)
    forks = forced_win_in_three_actions(b, player, board_size=size)
    if forks:
        for a in forks:
            after = b.with_move(a, player)
            assert len(scan_wins(after, player)) >= 2 and not scan_wins(after, -player)
        return dict(category='win_in_three', actions=list(forks), trainable=True, value=1,
                    answer_scope='all_nonwinning_moves_forcing_win_within_three_plies',
                    verification='two_distinct_win_points_no_opponent_counterwin')
    enemy_forks = forced_win_in_three_actions(b, -player, board_size=size)
    if enemy_forks:
        safe = defenses_against_forced_win_in_three(b, player, board_size=size)
        if safe:
            # This is a horizon-specific defense, not a proven draw or global best move.
            return dict(category='defend_three', actions=list(safe), trainable=True, value=None,
                        answer_scope='all_moves_avoiding_opponent_three_ply_win',
                        verification='exhaustive_short_threat_defense', needs_independent_defense_audit=True)
        return dict(result, category='unavoidable_short_loss')
    if deep:
        vcf = solve_vcf(b, player, SolveLimits(max_plies=9, max_nodes=5000, time_ms=50), board_size=size)
        if vcf.status == SolveStatus.PROVEN_WIN:
            return dict(result, category='vcf_proof_pending_audit', actions=list(vcf.winning_actions),
                        pv=list(vcf.principal_variation), solver_status=vcf.status.value,
                        answer_scope='proven_subset_requires_independent_certificate')
        vct = solve_vct(b, player, ThreatSolveLimits(max_plies=9, max_nodes=3000, time_ms=50,
                        max_attack_candidates=12, max_defenses=64), board_size=size)
        if vct.status == SolveStatus.PROVEN_WIN:
            return dict(result, category='vct_proof_pending_audit', actions=list(vct.winning_actions),
                        pv=list(vct.principal_variation), solver_status=vct.status.value,
                        answer_scope='proven_subset_requires_independent_certificate')
        return dict(result, category='deep_unresolved', solver_status=vct.status.value)
    return dict(result, category='strategic_or_deeper_unclassified')
