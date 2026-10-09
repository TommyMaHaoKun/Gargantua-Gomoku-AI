"""Opt-in installed-runtime check, without exposing weights or private diagnostics."""
import json
import os
import sys
from pathlib import Path


def run(destination):
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    from . import agents, paths, desktop
    from .github_updates import sync
    import developer_ui as ui
    paths.initialize()
    data = agents.catalog(); checks = []
    for backend in (('eigen',) if sys.platform == 'darwin' else ('opencl', 'eigen')):
        entry = next(e for e in data['models'] if e['id'] == data['default'])
        if entry['family'] != 'katagomo':
            continue
        agent = agents.NewAgent(entry, backend=backend, visits=8)
        try:
            board = [[0]*19 for _ in range(19)]
            move = agent.choose_move(board, ai_color=1, history=[])
            assert all(0 <= int(x) < 19 for x in move)
            checks.append({'model': entry['id'], 'requested': backend, 'backend': agent.backend, 'move': move})
            if sys.platform == 'darwin':
                for size in (9, 13, 15, 19, 20):
                    empty = [[0]*size for _ in range(size)]
                    move = agent.choose_move(empty, ai_color=1, history=[])
                    assert len(move) == 2 and all(0 <= int(x) < size for x in move)
                checks.append({'gargantua': 'all five board sizes returned legal moves'})
        finally:
            agent.close()
    old = next((e for e in data['models'] if e['family'] == 'legacy'), None)
    if old:
        agent = agents.LegacyAgent(old)
        board = [[0]*19 for _ in range(19)]
        for x in range(4): board[9][x] = 1
        assert tuple(agent.choose_move(board, ai_color=1)) == (4, 9)
        checks.append({'legacy': 'load and immediate win passed'})
        agent.close()
    rapfi = next((e for e in data['models'] if e['family'] == 'rapfi'), None)
    assert rapfi is not None, 'Bundled Rapfi missing from model panel'
    third_party = agents.load_agent(rapfi)
    try:
        for size in (9, 13, 15, 19, 20):
            for color in (1, 2):
                board = [[0]*size for _ in range(size)]
                y = size//2
                for x in range(1, 5): board[y][x] = color
                board[y][0] = 3-color
                for x in (0, 2, 4): board[0][x] = 3-color
                if color == 2: board[0][6] = 1
                assert third_party.choose_move(board, ai_color=color) == (5, y)
        checks.append({'rapfi': 'all five boards, both colors, forced wins passed', 'third_party': True})
    finally:
        third_party.close()
    if sys.platform == 'win32':
        agent = agents.public_agent()
        board = [[0]*19 for _ in range(19)]
        move = agent.choose_move(board, ai_color=1)
        checks.append({'public': agent.backend, 'move': move})
        agent.close(); agents._public_agent = None
    ui.pygame.init(); ui.configure_board(19)
    screen = ui.pygame.display.set_mode((ui.SCREEN_WIDTH, ui.SCREEN_HEIGHT))
    panel = desktop.ModelPanel(ui, rapfi['id'], 'Rapfi 第三方引擎已验证')
    panel.draw(screen)
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    ui.pygame.image.save(screen, str(destination/'model-library.png'))
    if sys.platform == 'darwin':
        from tkinter import Tk
        window = Tk(); window.withdraw(); window.update(); window.destroy()
        checks.append({'dialogs': 'macOS Tk initialization passed'})
    ui.pygame.quit()
    result = {'passed': True, 'checks': checks, 'models': len(data['models']),
              'update': 'skipped in CI; no credentials bundled' if os.environ.get('CI') else sync()}
    (destination/'installed-runtime.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return 0
