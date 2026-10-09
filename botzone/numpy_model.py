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
