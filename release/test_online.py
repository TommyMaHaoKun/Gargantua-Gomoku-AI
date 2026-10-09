"""Regression checks for public API validation and failure-safe desktop play."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest

os.environ['SDL_VIDEODRIVER']='dummy'
os.environ['SDL_AUDIODRIVER']='dummy'
os.environ['GOMOKU_UI_SCALE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from server import validate_position
from remote_agent import RemoteAgent


class ValidationTests(unittest.TestCase):
    def test_valid_black_opening_and_white_reply(self):
        grid = [[0]*19 for _ in range(19)]
        self.assertEqual(validate_position({'grid':grid,'ai_color':1,'last_move':None})[1],1)
        grid[9][9]=1
        self.assertEqual(validate_position({'grid':grid,'ai_color':2,'last_move':[9,9]})[2],(9,9))

    def test_rejects_invalid_state(self):
        grid = [[0]*19 for _ in range(19)]
        bad = [None,{}, {'grid':grid,'ai_color':2,'last_move':None},
               {'grid':grid,'ai_color':True,'last_move':None},
               {'grid':grid[:18],'ai_color':1,'last_move':None},
               {'grid':grid,'ai_color':1,'last_move':[0,0]}]
        bool_grid = [row[:] for row in grid]
        bool_grid[0][0] = True
        bad.append({'grid':bool_grid,'ai_color':2,'last_move':[0,0]})
        for payload in bad:
            with self.subTest(payload_type=type(payload)):
                with self.assertRaises(ValueError): validate_position(payload)

    def test_rejects_finished_board(self):
        grid = [[0]*19 for _ in range(19)]
        grid[9][4:9]=[1]*5
        for x in (0,2,4,6): grid[0][x]=2
        with self.assertRaises(ValueError): validate_position({'grid':grid,'ai_color':2,'last_move':[8,9]})

    def test_client_rejects_invalid_server_move(self):
        agent = RemoteAgent.__new__(RemoteAgent)
        grid = [[0]*19 for _ in range(19)]
        grid[9][9]=1
        for move in ([9,9],[19,1],[True,1],None,[1]):
            agent.request = lambda *args,move=move: {'move':move}
            with self.assertRaises(RuntimeError): agent.choose_move(grid,(9,9),2)


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/'Gomoku AI player V1.0.py'
        spec = importlib.util.spec_from_file_location('tested_desktop',path)
        cls.ui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ui)
        cls.ui.pygame.init()
        cls.ui.pygame.display.set_mode((cls.ui.SCREEN_WIDTH,cls.ui.SCREEN_HEIGHT))

    @classmethod
    def tearDownClass(cls): cls.ui.pygame.quit()

    def test_network_failure_does_not_commit_fallback_and_undo_resets(self):
        class FailedAgent:
            requires_network=True
            label='Offline test'
            def choose_move(self,*args,**kwargs): raise RuntimeError('simulated outage')
        ui = self.ui
        stone = ui.pygame.Surface((ui.STONE_D,ui.STONE_D),ui.pygame.SRCALPHA)
        game = ui.CLS_gomoku(stone,stone,ai_agent=FailedAgent())
        game.grid_init(1)
        game.grid[9][9]=1
        game.move_history=[(9,9,1)]
        game.move_count=1
        game.turn=2
        game._calculate_ai_move([row[:] for row in game.grid],(9,9),game.game_generation,2)
        game.update()
        self.assertEqual(game.move_count,1)
        self.assertEqual(game.turn,2)
        self.assertIsNotNone(game.ai_error)
        self.assertEqual(game._status_lines()[0],'Connection interrupted')
        self.assertTrue(game.undo())
        self.assertIsNone(game.ai_error)


if __name__ == '__main__': unittest.main()
