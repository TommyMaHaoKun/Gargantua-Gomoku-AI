"""Garguantua - the competition build of the Gomoku program / 五子棋比赛版。

The interface is the Realthink classroom one: the banner, the yellow board and
the two stone bitmaps, in an 800x600 window.  Each stone carries its move
number, the latest one is boxed in red, the board edges are numbered 1-19, and
the side column holds the player's name and the three competition buttons -
new game, choose black or white, and undo.

界面沿用课堂版：横幅、黄色棋盘与两个棋子位图，窗口 800×600。棋子上标注手数，
最后一手用红框标出，棋盘四边标注 1-19 坐标，右栏为玩家名输入框与三个按钮：
重新开始、选择执黑/执白、悔棋。

The move itself comes from the G240 network through :mod:`competition.engine`,
which uses the graphics card when the machine has a usable one and the
processor otherwise.  That choice is never shown here.
"""
import queue
import sys
import threading
import traceback
from pathlib import Path

import pygame

from .engine import DATA, SECONDS, Brain

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
ASSETS = ROOT / 'competition'

TITLE = 'Garguantua'
SCREEN_WIDTH, SCREEN_HEIGHT = 800, 600
BOARD_ORDER, CELL = 19, 25
BOARD_PAD = 20                       # quiet zone that carries the coordinates
BOARD_X, BOARD_Y = 12, 88            # where the board picture sits
BOARD_SPAN = (BOARD_ORDER - 1) * CELL
BOARD_SURF = BOARD_SPAN + BOARD_PAD * 2
ORIGIN_X, ORIGIN_Y = BOARD_X + BOARD_PAD, BOARD_Y + BOARD_PAD
PANEL_X = BOARD_X + BOARD_SURF + 14
PANEL_W = SCREEN_WIDTH - PANEL_X - 14

EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
NAME_LIMIT = 14

BACKGROUND = (180, 140, 0)
BOARD_FILL = (240, 200, 0)
LINE = (0, 0, 0)
COORD = (96, 74, 0)
TEXT = (255, 235, 150)
TEXT_DIM = (245, 220, 130)
BUTTON = (146, 112, 0)
BUTTON_HOT = (176, 136, 0)
BUTTON_ON = (240, 200, 0)
LABEL_ON = (40, 30, 0)
FIELD = (224, 186, 40)
FIELD_ON = (250, 224, 120)
MARK = (210, 30, 30)

THINKING, HUMAN_TURN, FINISHED = 'thinking', 'human', 'finished'


def is_five(grid, x, y, color):
    """Has the stone just played at (x, y) completed five in a row?"""
    for dx, dy in DIRECTIONS:
        count = 1
        for sign in (1, -1):
            nx, ny = x + sign * dx, y + sign * dy
            while (0 <= nx < BOARD_ORDER and 0 <= ny < BOARD_ORDER
                   and grid[ny][nx] == color):
                count += 1
                nx, ny = nx + sign * dx, ny + sign * dy
        if count >= 5:
            return True
    return False


def would_win(grid, x, y, color):
    if grid[y][x] != EMPTY:
        return False
    grid[y][x] = color
    won = is_five(grid, x, y, color)
    grid[y][x] = EMPTY
    return won


def _line_score(grid, x, y, dx, dy, color):
    length, ends = 1, 0
    for sign in (1, -1):
        nx, ny = x + sign * dx, y + sign * dy
        while (0 <= nx < BOARD_ORDER and 0 <= ny < BOARD_ORDER
               and grid[ny][nx] == color):
            length += 1
            nx, ny = nx + sign * dx, ny + sign * dy
        ends += (0 <= nx < BOARD_ORDER and 0 <= ny < BOARD_ORDER
                 and grid[ny][nx] == EMPTY)
    table = {5: 1000000, 4: (0, 15000, 120000), 3: (0, 800, 8000),
             2: (0, 80, 500), 1: (0, 0, 10)}
    if length >= 5:
        return table[5]
    return table[length][ends]


def emergency_move(grid, color):
    """A plain shape-counting move, used only if the engine cannot answer.

    引擎失效时的应急着法：先赢棋、再挡棋，其余按棋形计分。
    """
    opponent = BLACK + WHITE - color
    points = [(x, y) for y in range(BOARD_ORDER) for x in range(BOARD_ORDER)
              if grid[y][x] == EMPTY]
    if not points:
        return None
    for target in (color, opponent):
        for x, y in points:
            if would_win(grid, x, y, target):
                return x, y
    center = BOARD_ORDER // 2
    best, best_value = points[0], None
    for x, y in points:
        value = 0
        for dx, dy in DIRECTIONS:
            value += _line_score(grid, x, y, dx, dy, color) * 1.05
            value += _line_score(grid, x, y, dx, dy, opponent) * 1.15
        value += BOARD_ORDER - abs(x - center) - abs(y - center)
        if best_value is None or value > best_value:
            best, best_value = (x, y), value
    return best


def fitted(fonts, text, width):
    """Render ``text`` with the largest of ``fonts`` that stays inside width."""
    for font in fonts:
        picture = font.render(text, True, TEXT)
        if picture.get_width() <= width:
            return picture
    return fonts[-1].render(text, True, TEXT)


class Button:
    def __init__(self, label, y, action, height=38):
        self.label, self.action = label, action
        self.rect = pygame.Rect(PANEL_X, y, PANEL_W, height)
        self.selected = False

    def draw(self, screen, font, mouse):
        if self.selected:
            fill, colour = BUTTON_ON, LABEL_ON
        elif self.rect.collidepoint(mouse):
            fill, colour = BUTTON_HOT, TEXT
        else:
            fill, colour = BUTTON, TEXT
        pygame.draw.rect(screen, fill, self.rect)
        pygame.draw.rect(screen, LINE, self.rect, 2)
        label = font.render(self.label, True, colour)
        screen.blit(label, label.get_rect(center=self.rect.center))


class NameField:
    """The player's name, typed in and shown with the result. 玩家名输入框。"""

    def __init__(self, y, text='Player', height=32):
        self.rect = pygame.Rect(PANEL_X, y, PANEL_W, height)
        self.text = text
        self.focused = False

    def click(self, mx, my):
        self.focused = self.rect.collidepoint(mx, my)
        return self.focused

    def key(self, event):
        """Handle one key while focused; returns False when editing ends."""
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE,
                         pygame.K_TAB):
            self.focused = False
            return False
        if event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
        elif event.unicode and event.unicode.isprintable():
            if len(self.text) < NAME_LIMIT:
                self.text += event.unicode
        return True

    def draw(self, screen, label_font, font, caret):
        label = label_font.render('PLAYER', True, TEXT_DIM)
        screen.blit(label, (self.rect.x, self.rect.y - 20))
        pygame.draw.rect(screen, FIELD_ON if self.focused else FIELD, self.rect)
        pygame.draw.rect(screen, LINE, self.rect, 2)
        shown = self.text + ('|' if self.focused and caret else '')
        picture = font.render(shown, True, LABEL_ON)
        screen.blit(picture, (self.rect.x + 8, self.rect.centery - picture.get_height() // 2))


class Game:
    def __init__(self, screen, banner, black_stone, white_stone, brain):
        self.screen, self.banner = screen, banner
        self.stones = {BLACK: black_stone, WHITE: white_stone}
        self.brain = brain
        self.board = self.make_board()
        self.font = pygame.font.Font(None, 30)
        self.small = pygame.font.Font(None, 20)
        self.button_font = pygame.font.Font(None, 26)
        self.field_font = pygame.font.Font(None, 26)
        self.number_font = pygame.font.Font(None, 19)
        self.status_fonts = [pygame.font.Font(None, size) for size in (30, 26, 22, 18)]
        self.answers = queue.Queue()
        self.generation = 0
        self.human_color = BLACK
        self.name = NameField(148)
        self.buttons = [
            Button('Play as Black', 252, lambda: self.restart(BLACK)),
            Button('Play as White', 296, lambda: self.restart(WHITE)),
            Button('Undo', 356, self.undo),
            Button('New Game', 400, lambda: self.restart(self.human_color)),
        ]
        self.restart(BLACK)

    # ---------------------------------------------------------------- state
    @staticmethod
    def make_board():
        """The board picture, with 1-19 along all four edges. 四边标注坐标。"""
        surface = pygame.Surface((BOARD_SURF, BOARD_SURF))
        surface.fill(BOARD_FILL)
        last = BOARD_PAD + BOARD_SPAN
        for index in range(BOARD_ORDER):
            position = BOARD_PAD + index * CELL
            pygame.draw.line(surface, LINE, (BOARD_PAD, position), (last, position), 2)
            pygame.draw.line(surface, LINE, (position, BOARD_PAD), (position, last), 1)
        pygame.draw.rect(surface, LINE, (BOARD_PAD - 1, BOARD_PAD - 1,
                                         BOARD_SPAN + 3, BOARD_SPAN + 3), 1)
        for star_y in (3, 9, 15):
            for star_x in (3, 9, 15):
                pygame.draw.circle(surface, LINE, (BOARD_PAD + star_x * CELL,
                                                   BOARD_PAD + star_y * CELL), 3)
        font = pygame.font.Font(None, 17)
        for index in range(BOARD_ORDER):
            position = BOARD_PAD + index * CELL
            label = font.render(str(index + 1), True, COORD)
            for spot in ((BOARD_PAD // 2, position), (last + BOARD_PAD // 2, position),
                         (position, BOARD_PAD // 2), (position, last + BOARD_PAD // 2)):
                surface.blit(label, label.get_rect(center=spot))
        return surface

    @property
    def ai_color(self):
        return BLACK + WHITE - self.human_color

    def restart(self, human_color):
        self.human_color = human_color
        self.grid = [[EMPTY] * BOARD_ORDER for _ in range(BOARD_ORDER)]
        self.history = []
        self.winner = EMPTY
        self.note = ''
        self.generation += 1                    # abandon a running search
        self.state = HUMAN_TURN
        for button in self.buttons[:2]:
            button.selected = (button.label.endswith('Black')) == (human_color == BLACK)
        if self.ai_color == BLACK:
            self.ask_engine()

    @property
    def turn(self):
        return BLACK if len(self.history) % 2 == 0 else WHITE

    def play(self, x, y, color):
        self.grid[y][x] = color
        self.history.append((x, y, color))
        if is_five(self.grid, x, y, color):
            self.winner = color
            self.state = FINISHED
        elif len(self.history) == BOARD_ORDER * BOARD_ORDER:
            self.state = FINISHED
        return self.state == FINISHED

    # ----------------------------------------------------------------- moves
    def ask_engine(self):
        self.state = THINKING
        self.generation += 1
        generation = self.generation
        history, color = list(self.history), self.ai_color
        threading.Thread(target=self._think, args=(generation, history, color),
                         daemon=True).start()

    def _think(self, generation, history, color):
        note = ''
        try:
            move = self.brain.move(history, color)
        except Exception as error:
            if generation != self.generation:
                return          # abandoned by an undo, a new game or the exit
            (DATA / 'engine-error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            grid = [[EMPTY] * BOARD_ORDER for _ in range(BOARD_ORDER)]
            for x, y, played in history:
                grid[y][x] = played
            move, note = emergency_move(grid, color), 'Engine unavailable: ' + str(error)[:40]
        self.answers.put((generation, move, note))

    def collect(self):
        while True:
            try:
                generation, move, note = self.answers.get_nowait()
            except queue.Empty:
                return
            if generation != self.generation or move is None:
                continue                         # a restart or undo overtook it
            self.note = note
            x, y = move
            if self.grid[y][x] != EMPTY:
                continue
            self.play(x, y, self.ai_color)
            if self.state != FINISHED:
                self.state = HUMAN_TURN

    def undo(self):
        """Take back this player's last move and the reply that followed it."""
        if not self.history:
            return
        self.generation += 1                     # abandon a running search
        if self.history[-1][2] == self.ai_color:
            x, y, _ = self.history.pop()
            self.grid[y][x] = EMPTY
        if self.history and self.history[-1][2] == self.human_color:
            x, y, _ = self.history.pop()
            self.grid[y][x] = EMPTY
        self.winner = EMPTY
        self.note = ''
        self.state = HUMAN_TURN
        if self.turn == self.ai_color:
            self.ask_engine()

    def click_board(self, mx, my):
        if self.state != HUMAN_TURN or self.turn != self.human_color:
            return
        x = round((mx - ORIGIN_X) / CELL)
        y = round((my - ORIGIN_Y) / CELL)
        if not (0 <= x < BOARD_ORDER and 0 <= y < BOARD_ORDER):
            return
        if self.grid[y][x] != EMPTY:
            return
        if not self.play(x, y, self.human_color):
            self.ask_engine()

    def click(self, mx, my):
        if self.name.click(mx, my):
            return
        for button in self.buttons:
            if button.rect.collidepoint(mx, my):
                button.action()
                return
        self.click_board(mx, my)

    def key(self, event):
        """Route a key press; typing in the name field takes precedence."""
        if self.name.focused:
            self.name.key(event)
            return True
        if event.key == pygame.K_ESCAPE:
            return False
        if event.key in (pygame.K_r, pygame.K_RETURN, pygame.K_KP_ENTER):
            self.restart(self.human_color)
        elif event.key == pygame.K_u:
            self.undo()
        return True

    # ---------------------------------------------------------------- drawing
    def player(self):
        return self.name.text.strip()

    def status(self):
        if self.winner:
            if self.winner != self.human_color:
                return TITLE + ' wins'
            return (self.player() + ' wins') if self.player() else 'You win'
        if self.state == FINISHED:
            return 'Draw'
        if self.state == THINKING:
            return 'Thinking'
        return 'Your move'

    def draw_stones(self):
        screen = self.screen
        for number, (x, y, color) in enumerate(self.history, start=1):
            spot = (ORIGIN_X + x * CELL, ORIGIN_Y + y * CELL)
            stone = self.stones[color]
            screen.blit(stone, stone.get_rect(center=spot))
            label = self.number_font.render(str(number), True,
                                            (245, 240, 230) if color == BLACK else (30, 26, 20))
            screen.blit(label, label.get_rect(center=spot))
        if self.history:
            x, y, _ = self.history[-1]
            box = pygame.Rect(0, 0, CELL + 2, CELL + 2)
            box.center = (ORIGIN_X + x * CELL, ORIGIN_Y + y * CELL)
            pygame.draw.rect(screen, MARK, box, 2)

    def draw(self):
        screen, mouse = self.screen, pygame.mouse.get_pos()
        screen.fill(BACKGROUND)
        screen.blit(self.banner, ((SCREEN_WIDTH - self.banner.get_width()) // 2, 4))
        screen.blit(self.board, (BOARD_X, BOARD_Y))
        self.draw_stones()

        screen.blit(self.font.render(TITLE, True, TEXT), (PANEL_X, BOARD_Y + 4))
        caret = (pygame.time.get_ticks() // 500) % 2 == 0
        self.name.draw(screen, self.small, self.field_font, caret)
        screen.blit(self.small.render('NEXT', True, TEXT_DIM), (PANEL_X, 196))
        stone = self.stones[self.turn]
        screen.blit(stone, stone.get_rect(center=(PANEL_X + 13, 224)))
        status = fitted(self.status_fonts, self.status(), PANEL_W - 36)
        screen.blit(status, status.get_rect(midleft=(PANEL_X + 34, 224)))
        for button in self.buttons:
            button.draw(screen, self.button_font, mouse)
        hints = ('R  new game', 'U  undo', 'Esc  quit')
        for index, hint in enumerate(hints):
            screen.blit(self.small.render(hint, True, TEXT_DIM), (PANEL_X, 460 + index * 20))
        if self.note:
            screen.blit(self.small.render(self.note[:30], True, MARK), (PANEL_X, 540))


def fit_stone(stone, size):
    """Scale a stone bitmap to the grid, keeping its transparent surround."""
    alpha = pygame.Surface(stone.get_size(), pygame.SRCALPHA)
    alpha.blit(stone, (0, 0))
    return pygame.transform.smoothscale(alpha, (size, size))


def load_assets():
    banner = pygame.image.load(str(ASSETS / 'face01.bmp')).convert()
    banner.set_colorkey((0, 0, 0))
    stones = []
    for name in ('BCMan.bmp', 'WCMan.bmp'):
        stone = pygame.image.load(str(ASSETS / name)).convert()
        stone.set_colorkey((255, 0, 0))
        stones.append(fit_stone(stone, CELL))
    return banner, stones[0], stones[1]


def self_test():
    """Play one forced position without a window, for the build to check.

    构建脚本用它验证打包后的 EXE：无界面下让引擎在必赢局面落子。
    """
    report = DATA / 'self-test.txt'
    history = [(4, 9, BLACK), (0, 0, WHITE), (5, 9, BLACK), (0, 1, WHITE),
               (6, 9, BLACK), (0, 2, WHITE), (7, 9, BLACK), (0, 3, WHITE)]
    brain = Brain(size=BOARD_ORDER)
    try:
        move = brain.move(history, BLACK)
        backend = 'gpu' if brain.gpu is not None else 'cpu'
        # The openings are also reported: the program must not prefer any fixed
        # point of its own. 同时报告开局着法，确认没有自定的固定开局。
        openings = [brain.move([], BLACK) for _ in range(3)]
        passed = move in ((3, 9), (8, 9))
        report.write_text('move=%s backend=%s seconds=%s ceiling=%s openings=%s %s\n'
                          % (move, backend, SECONDS, brain.ceiling, openings,
                             'PASS' if passed else 'FAIL'), encoding='utf-8')
        return 0 if passed else 1
    except Exception:
        report.write_text(traceback.format_exc(), encoding='utf-8')
        return 1
    finally:
        brain.close()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    if '--self-test' in sys.argv:
        return self_test()
    if sys.platform == 'win32':
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    pygame.init()
    pygame.key.set_repeat(400, 40)
    pygame.display.set_caption(TITLE)
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    banner, black_stone, white_stone = load_assets()
    pygame.display.set_icon(black_stone)
    brain = Brain(size=BOARD_ORDER)
    game = Game(screen, banner, black_stone, white_stone, brain)
    clock = pygame.time.Clock()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return 0
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    game.click(*event.pos)
                if event.type == pygame.KEYDOWN and not game.key(event):
                    return 0
            game.collect()
            game.draw()
            pygame.display.update()
            clock.tick(60)
    finally:
        game.generation += 1          # a search still running is now stale
        brain.close()
        pygame.quit()


if __name__ == '__main__':
    raise SystemExit(main())
