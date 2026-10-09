"""Competition build checks. The engine test needs the staged runtime."""
import os
import sys
import time

import pytest

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame

from competition import app as ui
from competition.engine import MODEL, Engine


class StubBrain:
    """Answers with the first empty point, so the UI can be tested alone."""

    def __init__(self):
        self.calls = []

    def move(self, history, ai_color):
        self.calls.append((list(history), ai_color))
        taken = {(x, y) for x, y, _ in history}
        for y in range(ui.BOARD_ORDER):
            for x in range(ui.BOARD_ORDER):
                if (x, y) not in taken:
                    return x, y
        return None

    def close(self):
        pass


@pytest.fixture
def game():
    pygame.init()
    screen = pygame.Surface((ui.SCREEN_WIDTH, ui.SCREEN_HEIGHT))
    stone = pygame.Surface((ui.CELL, ui.CELL))
    instance = ui.Game(screen, stone, stone, stone, StubBrain())
    yield instance
    pygame.quit()


def settle(game, timeout=5):
    """Let the background answer arrive, as the main loop would."""
    deadline = time.monotonic() + timeout
    while game.state == ui.THINKING and time.monotonic() < deadline:
        game.collect()
        time.sleep(0.01)
    game.collect()


def point(x, y):
    return ui.ORIGIN_X + x * ui.CELL, ui.ORIGIN_Y + y * ui.CELL


def test_five_in_a_row_is_detected():
    grid = [[ui.EMPTY] * ui.BOARD_ORDER for _ in range(ui.BOARD_ORDER)]
    for x in range(4, 8):
        grid[6][x] = ui.BLACK
    assert not ui.is_five(grid, 7, 6, ui.BLACK)
    grid[6][8] = ui.BLACK
    assert ui.is_five(grid, 8, 6, ui.BLACK)


def test_diagonal_five_at_the_edge():
    grid = [[ui.EMPTY] * ui.BOARD_ORDER for _ in range(ui.BOARD_ORDER)]
    for index in range(5):
        grid[index][index] = ui.WHITE
    assert ui.is_five(grid, 4, 4, ui.WHITE)


def test_emergency_move_wins_before_it_blocks():
    grid = [[ui.EMPTY] * ui.BOARD_ORDER for _ in range(ui.BOARD_ORDER)]
    for x in range(2, 6):
        grid[3][x] = ui.BLACK          # black completes five at (6, 3) or (1, 3)
    for x in range(2, 6):
        grid[9][x] = ui.WHITE          # white threatens five as well
    assert ui.emergency_move(grid, ui.BLACK) in ((6, 3), (1, 3))
    assert ui.emergency_move(grid, ui.WHITE) in ((6, 9), (1, 9))


def test_human_move_is_answered_by_the_engine(game):
    game.click(*point(9, 9))
    assert game.grid[9][9] == ui.BLACK
    settle(game)
    assert len(game.history) == 2
    assert game.history[1][2] == ui.WHITE
    assert game.state == ui.HUMAN_TURN


def test_clicks_beside_the_board_and_on_stones_are_ignored(game):
    game.click(ui.PANEL_X + 10, 260)             # the side column, not a point
    assert not game.history
    game.click(ui.ORIGIN_X - ui.CELL, ui.ORIGIN_Y)
    assert not game.history
    game.click(*point(3, 3))
    settle(game)
    before = len(game.history)
    game.click(*point(3, 3))
    assert len(game.history) == before


def test_undo_takes_back_both_stones(game):
    game.click(*point(9, 9))
    settle(game)
    game.click(*point(9, 10))
    settle(game)
    assert len(game.history) == 4
    game.undo()
    assert len(game.history) == 2
    assert game.grid[10][9] == ui.EMPTY
    assert game.state == ui.HUMAN_TURN
    assert game.turn == game.human_color


def test_undo_discards_a_running_search(game):
    game.click(*point(9, 9))
    game.undo()                        # while the answer is still on its way
    settle(game)
    assert game.history == []
    assert game.grid[9][9] == ui.EMPTY


def test_playing_white_lets_the_engine_open(game):
    game.restart(ui.WHITE)
    assert game.ai_color == ui.BLACK
    settle(game)
    assert len(game.history) == 1
    assert game.history[0][2] == ui.BLACK
    assert game.buttons[1].selected and not game.buttons[0].selected


def test_new_game_clears_the_board(game):
    game.click(*point(9, 9))
    settle(game)
    game.restart(game.human_color)
    assert game.history == []
    assert all(cell == ui.EMPTY for row in game.grid for cell in row)
    assert game.status() == 'Your move'


def test_a_win_finishes_the_game(game):
    for x in range(4):
        game.play(x, 5, ui.BLACK)
    game.human_color = ui.BLACK
    assert game.play(4, 5, ui.BLACK)
    assert game.winner == ui.BLACK and game.state == ui.FINISHED
    assert game.status() == 'Player wins'
    game.name.text = ''
    assert game.status() == 'You win'
    game.click(*point(10, 10))         # the finished board ignores clicks
    assert len(game.history) == 5


def press(key, unicode=''):
    return pygame.event.Event(pygame.KEYDOWN, key=key, unicode=unicode, mod=0)


def test_the_name_field_takes_the_keyboard_while_focused(game):
    assert game.name.click(*game.name.rect.center)
    for letter in 'Li':
        game.key(press(ord(letter), letter))
    game.key(press(pygame.K_r, 'r'))               # a letter, not "new game"
    assert game.name.text == 'PlayerLir'
    game.key(press(pygame.K_BACKSPACE))
    assert game.name.text == 'PlayerLi'
    game.key(press(pygame.K_RETURN))               # Enter leaves the field
    assert not game.name.focused
    assert game.status() == 'Your move'
    game.play(1, 1, game.human_color)
    game.key(press(pygame.K_r, 'r'))               # now R restarts again
    assert game.history == []
    assert game.name.text == 'PlayerLi'


def test_the_name_field_is_limited_and_clicking_elsewhere_leaves_it(game):
    game.name.click(*game.name.rect.center)
    for _ in range(40):
        game.key(press(ord('x'), 'x'))
    assert len(game.name.text) == ui.NAME_LIMIT
    game.click(*point(4, 4))                       # the board, not the field
    assert not game.name.focused                   # leaves the field and plays
    assert game.history[0][:2] == (4, 4)


def test_escape_quits_only_outside_the_name_field(game):
    game.name.click(*game.name.rect.center)
    assert game.key(press(pygame.K_ESCAPE)) is True
    assert not game.name.focused
    assert game.key(press(pygame.K_ESCAPE)) is False


@pytest.mark.skipif(not MODEL.is_file(), reason='staged engine runtime is absent')
def test_the_real_engine_answers_a_position():
    engine = Engine('eigen')
    engine.start(300)
    try:
        # Four black stones in a row: the engine must take the fifth point.
        history = [(4, 9, ui.BLACK), (0, 0, ui.WHITE), (5, 9, ui.BLACK), (0, 1, ui.WHITE),
                   (6, 9, ui.BLACK), (0, 2, ui.WHITE), (7, 9, ui.BLACK), (0, 3, ui.WHITE)]
        assert engine.move(history, ui.BLACK, visits=100) in ((3, 9), (8, 9))
    finally:
        engine.close()
