"""Explicit five-ply winning certificates; verifier uses only coordinate rule scans."""
from .tactical_solver import FreestyleBoard, forced_win_in_three_actions
from .classified_tactics import scan_wins


def motifs(board, move, player):
    """Geometrical labels only: they do not assert forced victory."""
    after=board.with_move(move,player);y,x=divmod(move,board.size)
    fours=threes=0
    for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
        line=''
        for t in range(-5,6):
            xx,yy=x+t*dx,y+t*dy
            if not (0<=xx<board.size and 0<=yy<board.size):line+='2'
            else:
                v=after.cells[yy*board.size+xx];line+='1' if v==player else '0' if v==0 else '2'
        four=any(s<=5<s+5 and line[s:s+5].count('1')==4 and line[s:s+5].count('0')==1 for s in range(7))
        three=any(s<=5<s+6 and line[s:s+6] in ('011100','001110','010110','011010') for s in range(6))
        fours+=four;threes+=three
    tags=[]
    if fours>=2:tags.append('double_four_shape')
    if fours and threes:tags.append('four_three_shape')
    if threes>=2:tags.append('double_three_shape')
    return tags


def prove_five(board, move, player):
    """Find a sufficient <=5-ply win, listing a witness for every opponent reply.

    None is UNKNOWN, never a loss. A certificate proves this move, not that
    it is the only correct move or the shortest win.
    """
    if board.cells[move] or board.has_five(1) or board.has_five(-1):return None
    after=board.with_move(move,player)
    if after.has_five(player):return dict(move=move,player=player,immediate=True,branches=[])
    if after.winning_actions(-player):return None
    attacks=forced_win_in_three_actions(after,player,board_size=board.size)
    branches=[]
    for defense in after.legal_actions():
        defended=after.with_move(defense,-player)
        wins=defended.winning_actions(player)
        if wins:
            branches.append(dict(defense=defense,finish=wins[0]));continue
        witness=None
        for attack in attacks:
            if defended.cells[attack]:continue
            fork=defended.with_move(attack,player)
            points=fork.winning_actions(player)
            if len(points)>=2 and not fork.winning_actions(-player):
                witness=dict(defense=defense,attack=attack,winning_points=list(points[:2]));break
        if witness is None:return None
        branches.append(witness)
    return dict(move=move,player=player,immediate=False,branches=branches)


def verify_certificate(board, cert):
    """Independent verification: no tactical candidate generator or search call."""
    player=cert['player'];move=cert['move']
    assert player in (1,-1) and not board.cells[move]
    assert not board.has_five(1) and not board.has_five(-1)
    if cert['immediate']:
        assert move in scan_wins(board,player)
        return True
    after=board.with_move(move,player)
    assert not after.has_five(player)
    branches=cert['branches']
    assert len(branches)==len(after.legal_actions())
    assert {b['defense'] for b in branches}==set(after.legal_actions())
    enemy_wins=set(scan_wins(after,-player))
    assert not enemy_wins
    for branch in branches:
        defended=after.with_move(branch['defense'],-player)
        if 'finish' in branch:
            assert branch['finish'] in scan_wins(defended,player)
        else:
            fork=defended.with_move(branch['attack'],player)
            points=set(branch['winning_points'])
            assert len(points)>=2 and points.issubset(scan_wins(fork,player))
            assert not scan_wins(fork,-player)
    return True
