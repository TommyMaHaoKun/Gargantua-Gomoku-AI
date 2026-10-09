"""Model-free application entry point for the online Windows release."""
from pathlib import Path
import json
import os
import sys
import time
import traceback

def load_agent():
    from remote_agent import RemoteAgent
    return RemoteAgent()


def self_test(agent, destination):
    """Exercise the packaged dependencies, neural inference and final-board UI."""
    import pygame
    import gomoku_desktop as ui
    from alphazero_training.game_logger import GameReplayLogger

    destination.mkdir(parents=True, exist_ok=True)
    pygame.init()
    window = pygame.display.set_mode((ui.SCREEN_WIDTH, ui.SCREEN_HEIGHT))
    black = ui.make_stone(ui.STONE_D, (8,8,9), (74,72,76), spec=86, rim=(96,92,90))
    white = ui.make_stone(ui.STONE_D, (219,213,200), (255,253,248), spec=150, rim=(206,199,184))
    game = ui.CLS_gomoku(black, white, ai_agent=agent,
                        game_logger=GameReplayLogger(destination / 'play_logs'))
    checks = []
    assert agent.request('/health')['status'] == 'ok'
    checks.append('certificate_verified_server_health')
    board = [[0]*19 for _ in range(19)]
    board[9][9] = 1
    start = time.perf_counter()
    move = agent.choose_move(board, (9,9), ai_color=2)
    elapsed = time.perf_counter() - start
    assert move is not None and board[move[1]][move[0]] == 0
    checks.append('remote_256_mcts_legal_move')
    rect = pygame.Rect(ui.BOARD_X,ui.BOARD_Y,ui.BOARD_SURF,ui.BOARD_SURF)
    for name, winner in (('win',1),('loss',2),('draw',0)):
        game.grid_init(1)
        winning_stone = winner or 1
        other_stone = 3 - winning_stone
        history = []
        for index in range(5):
            if winning_stone == 2:
                history.append((index*2,3,1))
            history.append((5+index,9,winning_stone))
            if winning_stone == 1 and index < 4:
                history.append((index*2,3,other_stone))
        if winner == 0:
            # Balanced alternating row pairs have no five-in-a-row in any direction.
            history = [(x,y,1 if (x + 2*y)%4 < 2 else 2)
                       for y in range(19) for x in range(19)]
            black_moves = [m for m in history if m[2] == 1]
            white_moves = [m for m in history if m[2] == 2]
            history = []
            for index in range(max(len(black_moves),len(white_moves))):
                if index < len(black_moves): history.append(black_moves[index])
                if index < len(white_moves): history.append(white_moves[index])
        game.move_history = history
        for number,(x,y,color) in enumerate(history,1):
            game.grid[y][x] = color
            game.move_numbers[y][x] = number
        game.move_count = len(history)
        game.last_move = history[-1][:2]
        game.last_ai_move = next(m[:2] for m in reversed(history) if m[2] == 2)
        game.draw(window)
        board_before = pygame.image.tobytes(window.subsurface(rect),'RGB')
        game._finish_game(winner)
        game.draw(window)
        assert pygame.image.tobytes(window.subsurface(rect),'RGB') == board_before
        assert game._status_lines()[0] == {'win':'You win','loss':'Gargantua wins','draw':'Draw'}[name]
        pygame.image.save(window, str(destination / (name + '.png')))
        assert game.undo() and game.sysStat == 0 and game.winner == -1
        game.grid_init(1)
        assert game.move_count == 0 and game.sysStat == 0
        checks.append(name + '_board_unchanged_sidebar_undo_restart')
    assert len(list((destination/'play_logs'/'all_games').rglob('*.npz'))) == 3
    checks.append('writable_game_archives')
    pygame.quit()
    result = {'passed': True, 'checks': checks, 'device': 'remote CPU',
              'model': agent.model_label, 'simulations': agent.simulations,
              'remote_move_seconds': round(elapsed,3),
              'window': [ui.SCREEN_WIDTH,ui.SCREEN_HEIGHT]}
    (destination/'self-test.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return 0


def main():
    test_dir = next((arg.split('=',1)[1] for arg in sys.argv[1:] if arg.startswith('--self-test=')),None)
    if test_dir:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        os.environ['SDL_AUDIODRIVER'] = 'dummy'
        os.environ.setdefault('GOMOKU_UI_SCALE','1')
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
    data_dir = Path(os.environ.get('LOCALAPPDATA',Path.home()/'AppData'/'Local'))/'Gargantua'
    data_dir.mkdir(parents=True,exist_ok=True)
    with (data_dir/'application.log').open('w',encoding='utf-8',buffering=1) as log:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = log
        try:
            agent = load_agent()
            if test_dir:
                return self_test(agent,Path(test_dir))
            import gomoku_desktop
            return gomoku_desktop.main(ai_agent=agent,log_dir=data_dir/'play_logs')
        except Exception:
            traceback.print_exc()
            if not test_dir:
                import ctypes
                ctypes.windll.user32.MessageBoxW(None,
                    'Gargantua could not start. Please download the complete release again.\n\n'
                    'Details: ' + str(data_dir/'application.log'),'Gargantua',0x10)
            return 1
        finally:
            sys.stdout, sys.stderr = old_out, old_err
