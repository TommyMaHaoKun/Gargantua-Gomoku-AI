"""Exercise real adapters and UI transitions without moving the user's desktop."""
import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
os.environ['GOMOKU_UI_SCALE'] = '1'
import importlib.util
import json
from pathlib import Path
import time
from . import agents
from .desktop import make_game_class, ModelPanel
from .game_logger import GameReplayLogger

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/developer/verification'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('developer_ui', ROOT/'Guargantua Developer.py')
    ui = importlib.util.module_from_spec(spec); spec.loader.exec_module(ui)
    pg = ui.pygame; pg.init(); screen = pg.display.set_mode((ui.SCREEN_WIDTH, ui.SCREEN_HEIGHT))
    Game = make_game_class(ui)
    checks = []
    class FakeAgent:
        strict_errors = True
        supported_boards = (9,13,15,19,20)
        model_label = 'UI transition test'
        search_label = 'UI test double'; label = model_label
        def choose_move(self, grid, last_move=None, ai_color=1):
            return next((x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if not c)
    for n in (9,13,15,19,20):
        ui.configure_board(n)
        stone = ui.make_stone(ui.STONE_D, (8,8,9), (74,72,76))
        game = Game(stone, stone, ui.BOARD_X, ui.BOARD_Y, FakeAgent(), GameReplayLogger(OUT/str(n), board_size=n))
        assert len(game.grid) == n
        for x,y in ((0,0),(n-1,n-1),(n//2,n//2)):
            assert game.point_to_cell(*game.cell_center(x,y)) == (x,y)
        game.select_color(1); game.mouse_down(*game.cell_center(n//2,n//2))
        for worker in game._workers: worker.join(timeout=5)
        game.update(); assert game.move_count == 2
        assert game.undo() and game.move_count == 0
        game.ai_results.put((game.game_generation-1, (0,0), None)); game.update()
        assert game.move_count == 0
        game.mouse_down(*game.model_button.center); assert game.open_models
        game.eventkey(pg.K_s); assert game.assessFlag
        game.restart(); assert game.move_count == 0
        game.select_color(2)
        for worker in game._workers: worker.join(timeout=5)
        game.update(); assert game.move_count == 1 and game.grid[0][0] == 1
        game.turn=game.ai_color
        game.ai_results.put((game.game_generation,None,'test engine failure'));game.update()
        assert game.ai_error and game.move_count == 1
        game.eventkey(pg.K_t)
        for worker in game._workers: worker.join(timeout=5)
        game.update(); assert game.ai_error is None and game.move_count == 2
        # Keep a valid replay for close: the synthetic retry above intentionally skipped a human turn.
        game.grid_init(1);game.mouse_down(*game.cell_center(n//2,n//2))
        for worker in game._workers: worker.join(timeout=5)
        game.update();game.close()
        meta = list((OUT/str(n)/'all_games').glob('*.json'))
        assert meta and json.loads(meta[-1].read_text())['board_size'] == n
        game.draw(screen); pg.image.save(screen, OUT/f'board-{n}.png')
        checks.append(f'{n}: coordinates, colors, undo, restart, stale result, import button, overlay, error/retry, replay')
    panel = ModelPanel(ui, 'multi-g000072'); panel.draw(screen)
    pg.image.save(screen, OUT/'model-library.png')
    pg.quit()
    for e in agents.catalog()['models']:
        agents.model_path(e)
    checks.append('All model catalog hashes verified')
    (OUT/'ui-report.json').write_text(json.dumps({'passed': True, 'checks':checks},indent=2),encoding='utf-8')
    print(json.dumps({'passed': True, 'checks':checks},indent=2))


if __name__ == '__main__': main()
