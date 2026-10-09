"""Drive the real application event loop with real models on a hidden SDL surface."""
import os
os.environ['SDL_VIDEODRIVER']='dummy'
os.environ['SDL_AUDIODRIVER']='dummy'
os.environ['GOMOKU_UI_SCALE']='1'
import importlib.util
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch
from . import desktop, agents


def main():
    root=agents.ROOT;out=root/'build/developer/verification'
    spec=importlib.util.spec_from_file_location('developer_ui_integration',root/'Guargantua Developer.py')
    ui=importlib.util.module_from_spec(spec);spec.loader.exec_module(ui)
    pg=ui.pygame;games=[];panels=[];fail_next=[False];errors=[];checks=[]
    original_factory=desktop.make_game_class;original_panel=desktop.ModelPanel;original_load=agents.load_agent
    def factory(module):
        Base=original_factory(module)
        class Game(Base):
            def __init__(self,*a,**k):
                super().__init__(*a,**k);games.append(self)
        return Game
    class Panel(original_panel):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);panels.append(self)
    def load(entry):
        if fail_next[0]:
            fail_next[0]=False;raise RuntimeError('Controlled model-load failure')
        return original_load(entry)
    def wait(condition):
        deadline=time.monotonic()+90
        while not condition():
            if time.monotonic()>deadline:raise TimeoutError('UI transition timed out')
            time.sleep(.05)
        time.sleep(.1)
    def key(k):pg.event.post(pg.event.Event(pg.KEYDOWN,key=k))
    def click(pos):pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=pos))
    def open_panel():
        count=len(panels);key(pg.K_m);wait(lambda:len(panels)>count)
    def choose(first):
        for _ in range(100):key(pg.K_UP if first else pg.K_DOWN)
        key(pg.K_RETURN)
    def drive():
        try:
            wait(lambda:len(games)>=2 and isinstance(games[-1].ai_agent,agents.NewAgent))
            key(pg.K_b);click(games[-1].cell_center(9,9));wait(lambda:games[-1].move_count==2)
            checks.append('real new model startup and human/AI turn')
            old=games[-1];open_panel();choose(True)
            wait(lambda:games[-1] is not old and games[-1].ai_agent is agents._public_agent)
            checks.append('model selector switched to original public GPU engine')
            key(pg.K_b);click(games[-1].cell_center(9,9));wait(lambda:games[-1].move_count==2)
            old=games[-1];history=list(old.move_history);open_panel();fail_next[0]=True;count=len(panels);choose(False)
            wait(lambda:len(panels)>count and 'Controlled' in panels[-1].message)
            assert games[-1] is old and games[-1].move_history==history and not games[-1].loading
            checks.append('load failure preserved the active model and exact game history')
            key(pg.K_ESCAPE);time.sleep(.2)
            count=len(panels);click(dict(ui.board_size_buttons())[20].center);wait(lambda:len(panels)>count)
            assert ui.BOARD_ORDER==19
            checks.append('20x20 rejected for incompatible legacy model')
            old=games[-1];choose(False);wait(lambda:games[-1] is not old and isinstance(games[-1].ai_agent,agents.NewAgent))
            old=games[-1];click(dict(ui.board_size_buttons())[20].center);wait(lambda:games[-1] is not old and ui.BOARD_ORDER==20)
            key(pg.K_w);wait(lambda:games[-1].move_count==1)
            checks.append('new model loaded on 20x20 and played black opening')
            time.sleep(.2);pg.image.save(pg.display.get_surface(),out/'developer-preview.png')
            open_panel();time.sleep(.2);pg.image.save(pg.display.get_surface(),out/'model-library.png')
        except Exception as exc:
            errors.append(repr(exc))
        finally:
            pg.event.post(pg.event.Event(pg.QUIT))
    with patch.object(desktop,'make_game_class',factory),patch.object(desktop,'ModelPanel',Panel),patch.object(agents,'load_agent',load):
        worker=threading.Thread(target=drive,daemon=True);worker.start()
        code=desktop.run(ui);worker.join(timeout=2)
    if errors:raise AssertionError(errors)
    assert code==0
    report={'passed':True,'checks':checks}
    (out/'application-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
