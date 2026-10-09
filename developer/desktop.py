"""Developer controls layered over the verified public Pygame interface."""
from pathlib import Path
import json
import queue
import threading
import traceback
from . import agents
from .game_logger import GameReplayLogger

ROOT = Path(__file__).resolve().parents[1]


class UnloadedAgent:
    strict_errors = True
    model_label = 'Select a model'
    search_label = 'No model loaded'
    label = model_label
    supported_boards = (9, 13, 15, 19, 20)
    def choose_move(self, *args, **kwargs):
        raise RuntimeError('Select a model first')
    def close(self):
        pass


def make_game_class(ui):
    pygame = ui.pygame
    class DeveloperGame(ui.CLS_gomoku):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.open_models = False
            self.loading = False
            self.developer_message = ''
            self.model_button = pygame.Rect(self.model_card.right-ui.S(156), self.model_card.y+ui.S(9), ui.S(144), ui.S(25))

        def _draw_model(self, screen):
            super()._draw_model(screen)
            self._draw_button(screen, self.model_button, 'Models / Import  M', ui.CARD, ui.BORDER, ui.INK, radius=ui.S(6))

        def _status_lines(self):
            if self.loading:
                return 'Loading model...', ui.ACCENT, 'First GPU load may take a few minutes'
            if isinstance(self.ai_agent, UnloadedAgent):
                return 'Select a model', ui.ACCENT, 'Click Models / Import to begin'
            return super()._status_lines()

        def mouse_down(self, x, y):
            if not self.loading and self._search_mouse_down(x, y):
                return
            if self.model_button.collidepoint(x, y):
                if not self.loading:
                    self.open_models = True
                return
            if self.loading or isinstance(self.ai_agent, UnloadedAgent):
                return
            for size, rect in ui.board_size_buttons():
                if rect.collidepoint(x, y) and size not in self.ai_agent.supported_boards:
                    self.developer_message = '20x20 requires a new training model. Open Models / Import.'
                    self.open_models = True
                    return
            super().mouse_down(x, y)

        def eventkey(self, key, text=''):
            if self._search_key(key, text):
                return
            if key == pygame.K_m and not self.loading:
                self.open_models = True
                return
            if self.loading or isinstance(self.ai_agent, UnloadedAgent):
                return
            super().eventkey(key, text)

        def _start_ai_move(self):
            if self.loading or self.ai_thinking or self.ai_color is None or self.turn != self.ai_color or self.sysStat == 1:
                return
            self.ai_thinking = True; self.ai_error = None
            board = [r[:] for r in self.grid]
            history = list(self.move_history)
            # Capture this exact agent and board. A later model/board change cannot alter a worker.
            agent, generation, color, last = self.ai_agent, self.game_generation, self.ai_color, self.last_move
            def calculate():
                try:
                    if isinstance(agent, (agents.NewAgent, agents.LegacyAgent)):
                        move = agent.choose_move(board, last, ai_color=color, history=history)
                    else:
                        move = agent.choose_move(board, last, ai_color=color)
                    self.ai_results.put((generation, move, None))
                except Exception as exc:
                    self.ai_results.put((generation, None, str(exc)))
            worker = threading.Thread(target=calculate, daemon=True)
            self._workers = [w for w in self._workers if w.is_alive()] + [worker]
            worker.start()

    return DeveloperGame


class ModelPanel:
    def __init__(self, ui, current_id=None, message=''):
        self.ui = ui; self.current_id = current_id; self.message = message
        self.entries = agents.catalog()['models']
        self.selected = next((i for i, e in enumerate(self.entries) if e['id'] == current_id), 0)
        self.visible = 10
        self.offset = max(0, min(self.selected-5, len(self.entries)-self.visible))
        self.font = ui.load_font(('msyh.ttc', 'simhei.ttf'), ui.S(15))
        self.small = ui.load_font(('msyh.ttc', 'simhei.ttf'), ui.S(13))
        self.title = ui.load_font(ui.SERIF, ui.S(30))
        self.rect = ui.pygame.Rect(ui.S(110), ui.S(85), ui.SCREEN_WIDTH-ui.S(220), ui.SCREEN_HEIGHT-ui.S(170))
        self.buttons = {}

    def draw(self, screen):
        ui = self.ui; pg = ui.pygame; r = self.rect
        shade = pg.Surface(screen.get_size(), pg.SRCALPHA); shade.fill((20, 18, 16, 145)); screen.blit(shade, (0, 0))
        ui.draw_card(screen, r, radius=ui.S(18))
        ui.draw_text(screen, self.title, ui.INK, 'Model library', r.x+ui.S(28), r.y+ui.S(22))
        ui.draw_text(screen, self.font, ui.INK_SOFT, '私有模型库 · 选择历史最佳 / 本轮冠军，或导入模型文件', r.x+ui.S(28), r.y+ui.S(66))
        ui.draw_text(screen, self.small, ui.INK_MUTED, '模型加载成功后会开始新对局。方向键选择，Enter 加载，Esc 返回。', r.x+ui.S(28), r.y+ui.S(94))
        top = r.y+ui.S(128); row_h = ui.S(31)
        for row, index in enumerate(range(self.offset, min(len(self.entries), self.offset+self.visible))):
            entry = self.entries[index]
            box = pg.Rect(r.x+ui.S(24), top+row*row_h, r.w-ui.S(48), row_h-ui.S(2))
            if index == self.selected:
                pg.draw.rect(screen, ui.ACCENT_TINT, box, border_radius=ui.S(5))
            prefix = '● ' if entry['id'] == self.current_id else '  '
            ui.draw_text(screen, self.font, ui.INK, ui.fit_text(self.font, prefix+entry['name'], box.w-ui.S(260)), box.x+ui.S(9), box.y+ui.S(5))
            sizes = ' / '.join(str(n) for n in entry['boards'])
            ui.draw_text(screen, self.small, ui.INK_SOFT, sizes, box.right-ui.S(10), box.y+ui.S(6), 'right')
        entry = self.entries[self.selected]
        y = top+self.visible*row_h+ui.S(12)
        if entry['family'] == 'katagomo':
            detail = '本项目自行训练；内部晋升不等于已击败公开版。当前训练仅使用19×19。'
        elif entry['family'] == 'rapfi':
            detail = '第三方 Rapfi · Haobin Duan (dblue) 及贡献者 · GPLv3 · 非本项目训练 · CPU 推理'
        elif entry['family'] == 'public':
            detail = '公开版原生引擎及认证模型；GPU 优先，失败时转 CPU。'
        else:
            detail = '旧结构模型：原生训练尺寸 19×19；小棋盘居中适配；不支持 20×20。'
        if entry['id'].startswith('import-'):
            detail = '用户导入模型；训练来源和强度尚未验证。只支持兼容架构，加载失败会保留当前模型。'
        ui.draw_text(screen, self.small, ui.INK_SOFT, ui.fit_text(self.small, detail, r.w-ui.S(56)), r.x+ui.S(28), y)
        ui.draw_text(screen, self.small, ui.INK_MUTED, f"SHA256: {entry['sha256'][:32]}…    {self.selected+1} / {len(self.entries)}", r.x+ui.S(28), y+ui.S(25))
        if self.message:
            ui.draw_text(screen, self.small, ui.ACCENT, ui.fit_text(self.small, self.message, r.w-ui.S(56)), r.x+ui.S(28), y+ui.S(51))
        actions = [('load', '加载模型', 130), ('import', '导入模型…', 140), ('refresh', '刷新', 85), ('sync', '检查更新', 130), ('auth', 'GitHub 授权', 140), ('cancel', '返回', 85)]
        x = r.x+ui.S(28)
        for key, text, width in actions:
            box = pg.Rect(x, r.bottom-ui.S(65), ui.S(width), ui.S(38)); self.buttons[key] = box
            pg.draw.rect(screen, ui.ACCENT if key == 'load' else ui.CARD, box, border_radius=ui.S(8))
            pg.draw.rect(screen, ui.BORDER, box, 1, border_radius=ui.S(8))
            label = self.font.render(text, True, (255, 252, 250) if key == 'load' else ui.INK)
            screen.blit(label, label.get_rect(center=box.center)); x += ui.S(width+12)

    def event(self, event):
        pg = self.ui.pygame
        if event.type == pg.MOUSEWHEEL:
            self.offset = max(0, min(max(0, len(self.entries)-self.visible), self.offset-event.y))
        elif event.type == pg.KEYDOWN:
            if event.key == pg.K_ESCAPE: return 'cancel'
            if event.key == pg.K_RETURN: return 'load'
            if event.key in (pg.K_UP, pg.K_DOWN):
                self.selected = max(0, min(len(self.entries)-1, self.selected+(-1 if event.key == pg.K_UP else 1)))
                self.offset = max(0, min(self.selected, max(self.offset, self.selected-self.visible+1)))
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            for key, rect in self.buttons.items():
                if rect.collidepoint(event.pos): return key
            top = self.rect.y+self.ui.S(128)
            index = (event.pos[1]-top)//self.ui.S(31)
            if self.rect.x <= event.pos[0] < self.rect.right and 0 <= index < self.visible and self.offset+index < len(self.entries):
                self.selected = self.offset+index
        return None


def choose_import_file():
    from tkinter import Tk, filedialog
    root = Tk(); root.withdraw(); root.attributes('-topmost', True)
    try:
        return filedialog.askopenfilename(parent=root, title='导入 Gargantua 模型', initialdir=agents.LIBRARY,
            filetypes=[('Gargantua models', '*.pt *.pth *.bin *.bin.gz'), ('All files', '*.*')])
    finally:
        root.destroy()


def run(ui):
    from .paths import initialize
    from . import github_updates
    initialize()
    pg = ui.pygame
    ui.enable_dpi_awareness(); pg.init(); pg.display.set_caption(ui.APP_CAPTION)
    window = pg.display.set_mode((ui.SCREEN_WIDTH, ui.SCREEN_HEIGHT))
    Game = make_game_class(ui)
    loaded_agents = []; results = queue.Queue(); sync_results = queue.Queue(); closing = threading.Event()
    syncing = False
    current_id = None; panel = None
    ui.configure_board(19)
    def create_game(agent):
        black = ui.make_stone(ui.STONE_D, (8, 8, 9), (74, 72, 76), spec=86, rim=(96, 92, 90))
        white = ui.make_stone(ui.STONE_D, (219, 213, 200), (255, 253, 248), spec=150, rim=(206, 199, 184))
        logger = GameReplayLogger(agents.LOGS/'play_logs'/str(ui.BOARD_ORDER), board_size=ui.BOARD_ORDER)
        return Game(black, white, ui.BOARD_X, ui.BOARD_Y, agent, logger)
    game = create_game(UnloadedAgent())
    def begin_load(entry=None, import_path=None):
        game.loading = True; game.game_generation += 1; game.ai_thinking = False
        def load():
            agent = None
            try:
                chosen = agents.import_model(import_path) if import_path else entry
                agent = agents.load_agent(chosen)
                if import_path:
                    agents.register_import(chosen)
                if closing.is_set():
                    agents.dispose(agent); return
                results.put((chosen, agent, None))
            except Exception as exc:
                if agent:
                    agents.dispose(agent)
                traceback.print_exc()
                results.put((None, None, str(exc)))
        threading.Thread(target=load, daemon=True).start()
    data = agents.catalog()
    begin_load(next(e for e in data['models'] if e['id'] == data['default']))
    update_status = '正在后台检查 GitHub 模型更新…'
    def check_updates():
        sync_results.put(github_updates.sync())
    syncing = True
    threading.Thread(target=check_updates, daemon=True).start()
    clock = pg.time.Clock(); running = True
    try:
        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False; continue
                if panel:
                    action = panel.event(event)
                    if action == 'cancel': panel = None
                    elif action == 'refresh': panel = ModelPanel(ui, current_id, update_status)
                    elif action == 'auth':
                        try:
                            if github_updates.configure_account() and not syncing:
                                syncing = True; panel.message = '正在验证授权并检查更新…'
                                threading.Thread(target=check_updates, daemon=True).start()
                        except Exception:
                            panel.message = '无法保存 Windows 凭据，请重试。'
                    elif action == 'sync' and not syncing:
                        syncing = True; panel.message = '正在从私有 GitHub 仓库检查并下载模型更新…'
                        threading.Thread(target=check_updates, daemon=True).start()
                    elif action == 'load':
                        entry = panel.entries[panel.selected]; panel = None; begin_load(entry)
                    elif action == 'import':
                        try:
                            path = choose_import_file()
                            if path: panel = None; begin_load(import_path=path)
                        except Exception as exc:
                            panel.message = str(exc)
                    continue
                if event.type == pg.MOUSEBUTTONDOWN and event.button == 1: game.mouse_down(*event.pos)
                elif event.type == pg.MOUSEBUTTONUP and event.button == 1: game.mouse_up(*event.pos)
                elif event.type == pg.MOUSEMOTION: game.set_pointer(*event.pos)
                elif event.type == pg.KEYDOWN: game.eventkey(event.key, getattr(event, 'unicode', ''))
            try:
                entry, agent, error = results.get_nowait()
                game.loading = False
                if error:
                    panel = ModelPanel(ui, current_id, '加载失败：'+error)
                    if game.turn == game.ai_color: game._start_ai_move()
                else:
                    old = game.ai_agent
                    game._archive_unfinished_game('model_changed')
                    if ui.BOARD_ORDER not in agent.supported_boards: ui.configure_board(19)
                    game = create_game(agent); current_id = entry['id']; loaded_agents.append(agent)
                    if old is not agent:
                        threading.Thread(target=agents.dispose, args=(old,), daemon=True).start()
            except queue.Empty:
                pass
            try:
                update_status = sync_results.get_nowait(); syncing = False
                if panel:
                    panel = ModelPanel(ui, current_id, update_status)
                active = next((e for e in agents.catalog()['models'] if e['id'] == current_id), None)
                if active and isinstance(game.ai_agent, agents.NewAgent):
                    game.ai_agent.model_label = active['name']
                    game.ai_model_label = active['name']
            except queue.Empty:
                pass
            if game.pending_board_size is not None:
                size = game.pending_board_size
                game._archive_unfinished_game('board_size_changed'); game.game_generation += 1
                ui.configure_board(size); game = create_game(game.ai_agent)
            if not game.loading:
                game.update()
            if game.open_models:
                game.open_models = False; panel = ModelPanel(ui, current_id, game.developer_message or update_status)
                game.developer_message = ''
            game.draw(window)
            if panel: panel.draw(window)
            pg.display.flip(); clock.tick(60)
    finally:
        closing.set(); game.game_generation += 1; game.close()
        for agent in loaded_agents:
            if isinstance(agent, agents.NewAgent): agent.abort()
        if agents._public_agent is not None:
            agents._public_agent.close()
            agents._public_agent = None
        pg.quit()
    return 0
