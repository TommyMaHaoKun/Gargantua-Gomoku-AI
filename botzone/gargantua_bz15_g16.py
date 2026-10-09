# bz15-g16 Python timed revision: 256 simulations maximum, total soft budget 4 s.
import time, os, sys, json, signal
PROCESS_STARTED = time.perf_counter()
PAYLOAD = json.loads(sys.stdin.readline())
occupied = {(int(m['x']), int(m['y'])) for m in PAYLOAD['requests'] + PAYLOAD.get('responses', []) if int(m['x']) >= 0}
legal = [(x,y) for y in range(15) for x in range(15) if (x,y) not in occupied]
if not legal:
    raise ValueError('No legal move')
fx, fy = min(legal, key=lambda p: ((p[0]-7)**2+(p[1]-7)**2,p[1],p[0]))
BEST = {'response': {'x':fx,'y':fy}, 'debug': {'model':'bz15-g16','simulations':0,'reason':'startup_deadline_fallback'}}


def peak_rss_kib():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except ImportError:
        return 0  # Windows measured independently by the local verifier.

def remember(action, visits, reason):
    global BEST
    y,x = divmod(int(action),15)
    BEST = {'response':{'x':x,'y':y},'debug':{'model':'bz15-g16','simulations':visits,'reason':reason}}

def deadline_exit(signum, frame):
    BEST['debug']['deadline_exit'] = True
    BEST['debug']['peak_rss_kib'] = peak_rss_kib()
    BEST['debug']['total_seconds'] = time.perf_counter()-PROCESS_STARTED
    os.write(1, (json.dumps(BEST,separators=(',',':'))+'\n').encode('utf-8'))
    os._exit(0)

if hasattr(signal, 'setitimer'):
    signal.signal(signal.SIGALRM, deadline_exit)
    signal.setitimer(signal.ITIMER_REAL, max(0.001,5.0-(time.perf_counter()-PROCESS_STARTED)))
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
# Haokun Ma - bz15-g16 Python update, Botzone Python 3.6.
import json, math, os, sys, time
from types import SimpleNamespace
import numpy as np
BLACK, WHITE, EMPTY = 1, -1, 0
DIRECTIONS = ((1,0),(0,1),(1,1),(1,-1))
SEARCH_SECONDS = 4.0
MAX_SIMULATIONS = 256
class GomokuGame:
    __slots__ = ('size', 'win_length', 'board', 'player', 'last_action', 'move_count', 'terminal', 'winner')

    def __init__(self, size=19, win_length=5):
        self.size = size
        self.win_length = win_length
        self.board = np.zeros((size, size), dtype=np.int8)
        self.player = BLACK
        self.last_action = -1
        self.move_count = 0
        self.terminal = False
        self.winner = EMPTY

    def clone(self):
        game = object.__new__(GomokuGame)
        game.size = self.size
        game.win_length = self.win_length
        game.board = self.board.copy()
        game.player = self.player
        game.last_action = self.last_action
        game.move_count = self.move_count
        game.terminal = self.terminal
        game.winner = self.winner
        return game

    def legal_actions(self):
        return np.flatnonzero(self.board.ravel() == EMPTY).astype(np.int32)

    def candidate_actions(self, radius=2):
        """Return relevant local points while preserving every tactical move."""
        if self.move_count == 0:
            center = self.size // 2
            return np.asarray([center * self.size + center], dtype=np.int32)
        occupied = np.argwhere(self.board != EMPTY)
        candidates = set()
        for y, x in occupied:
            for candidate_y in range(max(0, y - radius), min(self.size, y + radius + 1)):
                for candidate_x in range(max(0, x - radius), min(self.size, x + radius + 1)):
                    if self.board[candidate_y, candidate_x] == EMPTY:
                        candidates.add(candidate_y * self.size + candidate_x)
        return np.asarray(sorted(candidates), dtype=np.int32)

    def winning_actions(self, player, radius=2):
        candidates = self.candidate_actions(radius)
        return np.asarray([int(action) for action in candidates if self.would_win(int(action), player)], dtype=np.int32)

    def would_win(self, action, player):
        y, x = divmod(int(action), self.size)
        if self.board[y, x] != EMPTY:
            return False
        for dx, dy in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                nx, ny = (x + sign * dx, y + sign * dy)
                while 0 <= nx < self.size and 0 <= ny < self.size and (self.board[ny, nx] == player):
                    count += 1
                    nx += sign * dx
                    ny += sign * dy
            if count >= self.win_length:
                return True
        return False

    def search_actions(self, radius=2):
        candidates = self.candidate_actions(radius)
        wins = [int(action) for action in candidates if self.would_win(int(action), self.player)]
        if wins:
            return np.asarray(wins, dtype=np.int32)
        forced_blocks = [int(action) for action in candidates if self.would_win(int(action), -self.player)]
        if forced_blocks:
            return np.asarray(forced_blocks, dtype=np.int32)
        return candidates

    def move_heuristic(self, action, player):
        """Pattern prior for attack and defence; learning still controls Q values."""
        y, x = divmod(int(action), self.size)
        if self.board[y, x] != EMPTY:
            return 0.0

        def shape_score(stone):
            total = 0.0
            for dx, dy in DIRECTIONS:
                length = 1
                open_ends = 0
                for sign in (1, -1):
                    nx, ny = (x + sign * dx, y + sign * dy)
                    while 0 <= nx < self.size and 0 <= ny < self.size and (self.board[ny, nx] == stone):
                        length += 1
                        nx += sign * dx
                        ny += sign * dy
                    if 0 <= nx < self.size and 0 <= ny < self.size and (self.board[ny, nx] == EMPTY):
                        open_ends += 1
                if length >= 5:
                    total += 1000000
                elif length == 4:
                    total += 120000 if open_ends == 2 else 18000 if open_ends == 1 else 0
                elif length == 3:
                    total += 8000 if open_ends == 2 else 900 if open_ends == 1 else 0
                elif length == 2:
                    total += 500 if open_ends == 2 else 80 if open_ends == 1 else 0
                elif open_ends == 2:
                    total += 10
            return total
        return shape_score(player) + 1.15 * shape_score(-player)

    def play(self, action):
        if self.terminal:
            raise ValueError('cannot play in a terminal position')
        y, x = divmod(int(action), self.size)
        if self.board[y, x] != EMPTY:
            raise ValueError(f'illegal move: {action}')
        stone = self.player
        self.board[y, x] = stone
        self.last_action = int(action)
        self.move_count += 1
        if self._is_win(x, y, stone):
            self.terminal = True
            self.winner = stone
        elif self.move_count == self.size * self.size:
            self.terminal = True
            self.winner = EMPTY
        self.player = -self.player

    def _is_win(self, x, y, stone):
        for dx, dy in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                nx, ny = (x + sign * dx, y + sign * dy)
                while 0 <= nx < self.size and 0 <= ny < self.size and (self.board[ny, nx] == stone):
                    count += 1
                    nx += sign * dx
                    ny += sign * dy
            if count >= self.win_length:
                return True
        return False

    def encode(self):
        planes = np.zeros((4, self.size, self.size), dtype=np.uint8)
        planes[0] = self.board == self.player
        planes[1] = self.board == -self.player
        if self.last_action >= 0:
            y, x = divmod(self.last_action, self.size)
            planes[2, y, x] = 1
        if self.player == BLACK:
            planes[3].fill(1)
        return planes

class Node:
    __slots__ = ('prior', 'to_play', 'visit_count', 'value_sum', 'children', 'noise_applied')

    def __init__(self, prior, to_play):
        self.prior = float(prior)
        self.to_play = int(to_play)
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}
        self.noise_applied = False

    @property
    def expanded(self):
        return bool(self.children)

    @property
    def value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

def select_child(node, c_puct):
    sqrt_parent = math.sqrt(node.visit_count + 1.0)
    best_score = -float('inf')
    best_action = -1
    best_child = None
    for action, child in node.children.items():
        q_value = -child.value
        exploration = c_puct * child.prior * sqrt_parent / (1 + child.visit_count)
        score = q_value + exploration
        if score > best_score:
            best_score = score
            best_action = action
            best_child = child
    if best_child is None:
        raise RuntimeError('selection requested on an unexpanded node')
    return (best_action, best_child)

def expand_node(node, game, logits, config=None):
    radius = config.candidate_radius if config is not None else 2
    heuristic_weight = config.heuristic_prior_weight if config is not None else 0.35
    legal = game.search_actions(radius)
    if legal.size == 0:
        return
    legal_logits = logits[legal].astype(np.float64)
    if heuristic_weight:
        heuristic = np.asarray([game.move_heuristic(int(action), node.to_play) for action in legal], dtype=np.float64)
        legal_logits += heuristic_weight * np.log1p(heuristic)
    legal_logits -= legal_logits.max()
    probabilities = np.exp(legal_logits)
    probabilities /= probabilities.sum()
    next_player = -node.to_play
    node.children = {int(action): Node(float(probability), next_player) for action, probability in zip(legal, probabilities)}

def backup(path, value, leaf_to_play):
    for node in path:
        node.visit_count += 1
        node.value_sum += value if node.to_play == leaf_to_play else -value

def reconstruct(payload):
    requests, responses = (payload['requests'], payload.get('responses', []))
    if len(requests) != len(responses) + 1:
        raise ValueError('Expected one new request after complete response history')
    game = GomokuGame(15, 5)
    for i, request in enumerate(requests):
        x, y = (int(request['x']), int(request['y']))
        if (x, y) == (-1, -1):
            if i != 0:
                raise ValueError('Only the initial black request may be empty')
        else:
            if not (0 <= x < 15 and 0 <= y < 15):
                raise ValueError('Request outside board')
            game.play(y * 15 + x)
        if i < len(responses):
            x, y = (int(responses[i]['x']), int(responses[i]['y']))
            if not (0 <= x < 15 and 0 <= y < 15):
                raise ValueError('Response outside board')
            game.play(y * 15 + x)
    if game.terminal:
        raise ValueError('Cannot act after game over')
    return game

def choose(model, game, seconds=SEARCH_SECONDS, max_simulations=MAX_SIMULATIONS):
    started = time.perf_counter()
    deadline = min(started + seconds, PROCESS_STARTED + 4.0)
    config = SimpleNamespace(candidate_radius=2, heuristic_prior_weight=0.35, c_puct=2.0)
    actions = game.search_actions(2)
    if not len(actions):
        raise ValueError('No legal moves')
    if len(actions) == 1:
        return (int(actions[0]), {'simulations': 0, 'reason': 'single_candidate_or_forced', 'seconds': time.perf_counter() - started})
    own_wins = [int(a) for a in actions if game.would_win(int(a), game.player)]
    if own_wins:
        return (own_wins[0], {'simulations': 0, 'reason': 'immediate_win', 'seconds': time.perf_counter() - started})
    root = Node(1.0, game.player)
    iteration_started = time.perf_counter()
    policy, _ = evaluate(model, game)
    expand_node(root, game, policy, config)
    simulations = 0
    slowest_iteration = time.perf_counter() - iteration_started
    best = max(root.children, key=lambda a: root.children[a].prior)
    remember(best, simulations, 'root_policy')
    while simulations < max_simulations and peak_rss_kib() < 210*1024 and time.perf_counter() + max(0.20, 2.0*slowest_iteration) < deadline:
        iteration_started = time.perf_counter()
        position, node, path = (game.clone(), root, [root])
        while node.expanded and (not position.terminal):
            action, node = select_child(node, config.c_puct)
            position.play(action)
            path.append(node)
        if position.terminal:
            value = 0.0 if position.winner == EMPTY else 1.0 if position.winner == position.player else -1.0
        else:
            policy, value = evaluate(model, position)
            expand_node(node, position, policy, config)
        backup(path, value, position.player)
        simulations += 1
        slowest_iteration = max(slowest_iteration, time.perf_counter()-iteration_started)
        best = max(root.children, key=lambda a: (root.children[a].visit_count, root.children[a].prior, -a))
        remember(best, simulations, 'completed_search')
    action = max(root.children, key=lambda a: (root.children[a].visit_count, root.children[a].prior, -a))
    return (int(action), {'simulations': simulations, 'reason': 'time_limited_puct', 'seconds': time.perf_counter() - started})
"""NumPy FP32 inference; unchanged exported weights, no Torch runtime overhead."""
import hashlib
import numpy as np
MODEL_SHA256='45e4bc77f4f39f270e7ebb0a1b3e5244fe3cad0a944e976aceb1744fff81e60c'

def conv2d(x,w):
    co,ci,kh,kw=w.shape
    n,_,h,width=x.shape
    if kh==kw==1:
        return np.dot(w[:,:,0,0],x[0].reshape(ci,-1)).reshape(n,co,h,width)
    p=np.pad(x,((0,0),(0,0),(kh//2,kh//2),(kw//2,kw//2)),mode='constant')
    # A bounded contiguous im2col buffer (about 2 MiB for the trunk).
    patches=np.empty((ci,kh,kw,h,width),dtype=np.float32)
    for y in range(kh):
        for z in range(kw):
            patches[:,y,z]=p[0,:,y:y+h,z:z+width]
    return np.dot(w.reshape(co,-1),patches.reshape(ci*kh*kw,h*width)).reshape(n,co,h,width)

class Reader:
    def __init__(self,path):
        self.f=open(path,'rb')
        digest=hashlib.sha256()
        while True:
            block=self.f.read(1048576)
            if not block:break
            digest.update(block)
        if digest.hexdigest()!=MODEL_SHA256:
            self.f.close()
            raise ValueError('Model SHA256 mismatch')
        self.f.seek(0)
    def line(self):
        line=self.f.readline()
        if not line:raise ValueError('Truncated model')
        return line.strip().decode('ascii')
    def weights(self,count):
        assert self.f.read(5)==b'@BIN@'
        raw=self.f.read(count*4)
        assert len(raw)==count*4 and self.f.read(1)==b'\n'
        return np.frombuffer(raw,dtype='<f4').copy()
    def conv(self):
        self.line()
        h,w,ci,co,dy,dx=[int(self.line()) for _ in range(6)]
        assert h%2 and w%2 and dy==dx==1
        weight=self.weights(h*w*ci*co).reshape(h,w,ci,co).transpose(3,2,0,1).copy()
        return lambda x:conv2d(x,weight)
    def linear(self):
        self.line()
        ci,co=int(self.line()),int(self.line())
        weight=self.weights(ci*co).reshape(ci,co)
        return lambda x:np.dot(x,weight)
    def bias(self):
        self.line()
        return self.weights(int(self.line())).reshape(1,-1)
    def norm(self):
        self.line()
        c,eps=int(self.line()),float(self.line())
        gamma,beta=int(self.line()),int(self.line())
        mean,variance=self.weights(c),self.weights(c)
        scale=self.weights(c) if gamma else np.ones(c,np.float32)
        shift=self.weights(c) if beta else np.zeros(c,np.float32)
        scale=scale/np.sqrt(variance+eps)
        shift=shift-mean*scale
        scale,shift=scale.reshape(1,c,1,1),shift.reshape(1,c,1,1)
        return lambda x:x*scale+shift
    def act(self):
        self.line()
        kind=self.line()
        if kind=='ACTIVATION_RELU':return lambda x:np.maximum(x,0)
        if kind=='ACTIVATION_IDENTITY':return lambda x:x
        if kind=='ACTIVATION_MISH':return lambda x:x*np.tanh(np.maximum(x,0)+np.log1p(np.exp(-np.abs(x))))
        raise ValueError('Unsupported activation '+kind)
    def nac(self):
        norm,act,conv=self.norm(),self.act(),self.conv()
        return lambda x:conv(act(norm(x)))
    def block(self):
        kind,name=self.line(),self.line()
        if kind=='ordinary_block':
            a,b=self.nac(),self.nac()
            return lambda x:x+b(a(x))
        if kind=='nested_bottleneck_block':
            count=int(self.line())
            a=self.nac()
            blocks=[self.block() for _ in range(count)]
            b=self.nac()
            def forward(x):
                y=a(x)
                for block in blocks:y=block(y)
                return x+b(y)
            return forward
        if kind=='gpool_block':
            norm,act=self.norm(),self.act()
            regular,gc=self.conv(),self.conv()
            gn,ga,linear=self.norm(),self.act(),self.linear()
            second=self.nac()
            def forward(x):
                y=act(norm(x))
                g=pool(ga(gn(gc(y))))
                return x+second(regular(y)+linear(g)[:,:,None,None])
            return forward
        raise ValueError('Unsupported block '+kind+' '+name)

def pool(x,value=False):
    flat=x.reshape(x.shape[0],x.shape[1],-1)
    mean=flat.mean(2)
    offset=float(x.shape[2]*x.shape[3])**0.5-14.0
    third=mean*(offset*offset/100.0-0.1) if value else flat.max(2)
    return np.concatenate((mean,mean*(offset/10.0),third),axis=1)

class Model:
    def __init__(self,path):
        r=Reader(path)
        try:
            self.name=r.line()
            assert int(r.line())==102
            assert int(r.line())==22 and int(r.line())==39
            assert r.line()=='trunk'
            count=int(r.line())
            self.geometry=[int(r.line()) for _ in range(5)]
            self.initial,self.global_linear=r.conv(),r.linear()
            self.blocks=[r.block() for _ in range(count)]
            self.norm,self.act=r.norm(),r.act()
            r.line()
            self.pc,self.pg=r.conv(),r.conv()
            self.pgn,self.pga,self.pgl=r.norm(),r.act(),r.linear()
            self.pn,self.pa,self.po,self.ppass=r.norm(),r.act(),r.conv(),r.linear()
            r.line()
            self.vc,self.vn,self.va=r.conv(),r.norm(),r.act()
            self.vl,self.vb,self.va2=r.linear(),r.bias(),r.act()
            self.vo,self.vob=r.linear(),r.bias()
            r.linear();r.bias();r.conv()
            assert not r.f.read().strip()
        finally:r.f.close()
    def __call__(self,spatial,glob):
        x=self.initial(spatial)+self.global_linear(glob)[:,:,None,None]
        for block in self.blocks:x=block(x)
        x=self.act(self.norm(x))
        g=pool(self.pga(self.pgn(self.pg(x))))
        p=self.pc(x)+self.pgl(g)[:,:,None,None]
        policy=self.po(self.pa(self.pn(p))).reshape(-1)
        v=pool(self.va(self.vn(self.vc(x))),value=True)
        v=self.vo(self.va2(self.vl(v)+self.vb))+self.vob
        return policy,v.reshape(-1)

def load_model(path=None):
    return Model(path or 'data/gargantua_bz15_g16.bin')

def evaluate(model,game):
    spatial=np.zeros((1,22,15,15),np.float32)
    spatial[0,0]=1
    spatial[0,1]=game.board==game.player
    spatial[0,2]=game.board==-game.player
    glob=np.zeros((1,39),np.float32)
    if game.last_action>=0:
        spatial[0,6,game.last_action//15,game.last_action%15]=1
        glob[0,1]=1
    logits,value=model(spatial,glob)
    probs=np.exp(value-value.max());probs/=probs.sum()
    return logits,float(probs[0]-probs[1])

def main():
    game = reconstruct(PAYLOAD)
    if time.perf_counter() >= PROCESS_STARTED + 3.5:
        deadline_exit(None,None)
    model = load_model(os.environ.get('GARGANTUA_WEIGHTS'))
    remaining = PROCESS_STARTED + 4.0-time.perf_counter()
    if remaining < 0.40:
        deadline_exit(None,None)
    action, stats = choose(model, game, seconds=remaining)
    y,x = divmod(action,15)
    stats.update(peak_rss_kib=peak_rss_kib(),backend='numpy-fp32',model='bz15-g16',input_vcf=False,model_sha256=MODEL_SHA256,
                 max_simulations=MAX_SIMULATIONS,total_seconds=time.perf_counter()-PROCESS_STARTED)
    if hasattr(signal,'setitimer'):
        signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({'response':{'x':x,'y':y},'debug':stats},separators=(',',':')))
    sys.stdout.flush()
    os._exit(0)
if __name__ == '__main__':
    main()
