"""This module and all private runtime modules are compiled before distribution."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
import traceback


def wipe(buffer):
    if buffer:
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(buffer)),0,len(buffer))


def load_agent():
    import numpy as np
    import torch
    from offline_seal import open_sealed
    from alphazero_training.play_agent import AlphaZeroGomokuAgent
    resource_dir = Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
    plaintext = open_sealed((resource_dir/'engine.dat').read_bytes())
    state = {}
    try:
        header_len = struct.unpack_from('<I',plaintext)[0]
        if not 0 < header_len < len(plaintext)-4: raise ValueError('Invalid model header')
        metadata = json.loads(memoryview(plaintext)[4:4+header_len].tobytes())
        start = 4+header_len
        for item in metadata.pop('tensors'):
            if item['dtype'] not in ('<f4','<i8'): raise ValueError('Invalid model tensor')
            count = int(np.prod(item['shape'])) if item['shape'] else 1
            dtype = np.dtype(item['dtype'])
            if item['bytes'] != count*dtype.itemsize or item['offset'] < 0: raise ValueError('Invalid tensor size')
            if start+item['offset']+item['bytes'] > len(plaintext): raise ValueError('Invalid tensor offset')
            array = np.frombuffer(plaintext,dtype=dtype,count=count,offset=start+item['offset']).reshape(item['shape'])
            state[item['name']] = torch.from_numpy(array)
        reference = (metadata.pop('reference_policy'),metadata.pop('reference_value'))
        metadata['best_model'] = state
        # load_state_dict copies tensor data into the network's own parameters.
        agent = AlphaZeroGomokuAgent(None,checkpoint_data=metadata)
        agent.offline_reference = reference
        agent.offline_model_digest = hashlib.sha256(plaintext).hexdigest()
        return agent
    finally:
        state.clear()
        wipe(plaintext)


def self_test(agent,destination):
    import pygame
    import numpy as np
    import torch
    import gomoku_desktop as ui
    from alphazero_training.game_logger import GameReplayLogger

    destination.mkdir(parents=True,exist_ok=True)
    checks = []
    assert agent.device.type == 'cpu'
    fixture = torch.zeros((1,4,19,19))
    fixture[0,0,9,9] = 1
    fixture[0,2,9,9] = 1
    with torch.inference_mode(): policy,value = agent.model(fixture)
    np.testing.assert_allclose(policy[0].numpy(),agent.offline_reference[0],rtol=1e-4,atol=2e-5)
    np.testing.assert_allclose(value[0].item(),agent.offline_reference[1],rtol=1e-4,atol=2e-5)
    checks.append('approved_model_neural_outputs_match')
    board = [[0]*19 for _ in range(19)]
    board[9][9] = 1
    started = time.perf_counter()
    move = agent.choose_move(board,(9,9),ai_color=2)
    elapsed = time.perf_counter()-started
    assert move is not None and board[move[1]][move[0]] == 0
    checks.append('offline_mcts_legal_move')
    for color in (1,2):
        for stone in (1,2):
            board = [[0]*19 for _ in range(19)]
            board[9][5:9] = [stone]*4
            assert agent.choose_move(board,(8,9),ai_color=color) in ((4,9),(9,9))
    checks.append('both_colors_win_and_block')
    pygame.init()
    window = pygame.display.set_mode((ui.SCREEN_WIDTH,ui.SCREEN_HEIGHT))
    black = ui.make_stone(ui.STONE_D,(8,8,9),(74,72,76),spec=86,rim=(96,92,90))
    white = ui.make_stone(ui.STONE_D,(219,213,200),(255,253,248),spec=150,rim=(206,199,184))
    game = ui.CLS_gomoku(black,white,ai_agent=agent,game_logger=GameReplayLogger(destination/'play_logs'))
    rect = pygame.Rect(ui.BOARD_X,ui.BOARD_Y,ui.BOARD_SURF,ui.BOARD_SURF)
    for name,winner in (('win',1),('loss',2),('draw',0)):
        game.grid_init(1)
        history=[]
        if winner:
            for i in range(5):
                if winner == 2: history.append((2*i,3,1))
                history.append((5+i,9,winner))
                if winner == 1 and i < 4: history.append((2*i,3,2))
        else:
            stones=[(x,y,1 if (x+2*y)%4 < 2 else 2) for y in range(19) for x in range(19)]
            blacks=[m for m in stones if m[2] == 1]
            whites=[m for m in stones if m[2] == 2]
            for i in range(len(blacks)):
                history.append(blacks[i])
                if i < len(whites): history.append(whites[i])
        game.move_history=history
        for number,(x,y,color) in enumerate(history,1):
            game.grid[y][x]=color
            game.move_numbers[y][x]=number
        game.move_count=len(history)
        game.last_move=history[-1][:2]
        game.last_ai_move=next(m[:2] for m in reversed(history) if m[2] == 2)
        game.draw(window)
        before=pygame.image.tobytes(window.subsurface(rect),'RGB')
        game._finish_game(winner)
        game.draw(window)
        assert pygame.image.tobytes(window.subsurface(rect),'RGB') == before
        pygame.image.save(window,str(destination/(name+'.png')))
        assert game.undo() and game.sysStat == 0
        game.grid_init(1)
        assert game.move_count == 0
        checks.append(name+'_board_unchanged_undo_restart')
    pygame.quit()
    from offline_seal import open_sealed
    encrypted=bytearray((Path(sys._MEIPASS)/'engine.dat').read_bytes())
    encrypted[-1] ^= 1
    try: open_sealed(bytes(encrypted))
    except ValueError: checks.append('tampered_model_rejected')
    else: raise AssertionError('Tampered model accepted')
    result={'passed':True,'checks':checks,'model':agent.model_label,'device':str(agent.device),
            'simulations':agent.simulations,'move_seconds':round(elapsed,3),
            'packed_sha256':agent.offline_model_digest,'torch':torch.__version__}
    (destination/'self-test.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return 0


def main():
    test_dir=next((a.split('=',1)[1] for a in sys.argv[1:] if a.startswith('--self-test=')),None)
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
    data_dir=Path(os.environ.get('LOCALAPPDATA',Path.home()/'AppData'/'Local'))/'GargantuaOffline'
    data_dir.mkdir(parents=True,exist_ok=True)
    if test_dir:
        os.environ['SDL_VIDEODRIVER']='dummy'
        os.environ['SDL_AUDIODRIVER']='dummy'
        os.environ.setdefault('GOMOKU_UI_SCALE','1')
        # Fail any attempted IP connection during the actual packaged self-test.
        import socket
        def forbid_network(*args,**kwargs): raise RuntimeError('Network forbidden in offline test')
        socket.socket.connect=forbid_network
        socket.create_connection=forbid_network
    with (data_dir/'application.log').open('w',encoding='utf-8',buffering=1) as log:
        old_out,old_err=sys.stdout,sys.stderr
        sys.stdout=sys.stderr=log
        try:
            agent=load_agent()
            if test_dir: return self_test(agent,Path(test_dir))
            import gomoku_desktop
            return gomoku_desktop.main(ai_agent=agent,log_dir=data_dir/'play_logs')
        except Exception:
            traceback.print_exc()
            if not test_dir:
                ctypes.windll.user32.MessageBoxW(None,'Gargantua Offline could not start.\n'
                    'Please use the complete, unmodified release.\n\nDetails: '+str(data_dir/'application.log'),
                    'Gargantua Offline',0x10)
            return 1
        finally: sys.stdout,sys.stderr=old_out,old_err
