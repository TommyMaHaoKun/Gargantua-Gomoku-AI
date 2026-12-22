"""Rapfi Mix9svq 15x15 freestyle inference for Python 3.6 and NumPy.

Port of Rapfi's mix9svqnnue.cpp and MixAccumulatorState, (C) Rapfi developers,
distributed under GPL-3.0-or-later. Inputs are the unmodified decompressed
freestyle network bytes and a chronological legal list of zero-based (x,y) moves.
"""
import hashlib
import struct

import numpy as np


RAW_SHA256 = "00b2a154098c6e6a3486718140b3371c1e7f4f710986b7dc6ca49b913460f6b1"
MODEL_SHA256 = "ecca39584dd8e48eab6e9caa83847ef6f4b3028dd4b3148715545adc64566ee3"
SHAPE_COUNT = 442503
POW3 = 3 ** np.arange(11, dtype=np.int32)


def head1_frame(data):
    """Decode this fixed LZ4 v1 linked-block frame; source and output SHA bind every byte."""
    if hashlib.sha256(data).hexdigest()!=MODEL_SHA256:
        raise ValueError("HEAD1 frame SHA256 mismatch")
    if data[:6]!=b"\x04\x22\x4d\x18\x4c\x40" or struct.unpack_from("<Q",data,6)[0]!=12409332:
        raise ValueError("Unexpected HEAD1 LZ4 frame type or size")
    cursor=15  # magic, flags, block size, uncompressed length, header checksum
    out=bytearray()
    while True:
        block=struct.unpack_from("<I",data,cursor)[0]
        cursor+=4
        if not block:
            break
        end=cursor+block
        initial=len(out)
        while cursor<end:
            token=data[cursor]
            cursor+=1
            literal=token>>4
            if literal==15:
                while True:
                    extra=data[cursor]
                    cursor+=1
                    literal+=extra
                    if extra<255:
                        break
            out.extend(data[cursor:cursor+literal])
            cursor+=literal
            if cursor==end:
                break
            distance=data[cursor] | data[cursor+1]<<8
            cursor+=2
            length=(token&15)+4
            if length==19:
                while True:
                    extra=data[cursor]
                    cursor+=1
                    length+=extra
                    if extra<255:
                        break
            pos=len(out)-distance
            if distance==0 or pos<0:
                raise ValueError("Invalid HEAD1 frame back-reference")
            if length<=distance:
                out.extend(out[pos:pos+length])
            else:
                out.extend((out[pos:] * ((length+distance-1)//distance))[:length])
        if cursor!=end or len(out)-initial>65536 or len(out)>12409332:
            raise ValueError("Invalid decompressed HEAD1 block size")
    if cursor+4!=len(data) or len(out)!=12409332:
        raise ValueError("Invalid HEAD1 frame length")
    return out


def border_code(left, right):
    if left == 5 and right == 5:
        return 0
    a, b = 5-left, 5-right
    if right == 5:
        return 2*3**11 + sum(3**(11-i) for i in range(1,a))
    u, v = min(a,b), min(a,b-1)
    return (3**11 + 2*sum(3**i for i in range(u))
            + 2*sum(3**(10-i) for i in range(v))
            + sum(3**i for i in range(u,b-1))
            + sum(3**(10-i) for i in range(v,a-1)))


def line_geometry():
    sources = np.full((4,225,11),225,dtype=np.int32)
    borders = np.zeros((4,225),dtype=np.int32)
    for d,(dx,dy) in enumerate(((1,0),(0,1),(1,-1),(1,1))):
        for cell in range(225):
            y,x = divmod(cell,15)
            distances = []
            for dist in range(-5,6):
                xx,yy = x-dist*dx,y-dist*dy
                if 0<=xx<15 and 0<=yy<15:
                    sources[d,cell,dist+5] = yy*15+xx
                    distances.append(dist)
            borders[d,cell] = border_code(max(distances),-min(distances))
    return sources,borders


def clipped8(x, shift, signed=False):
    return np.clip(np.right_shift(x,shift), -128 if signed else 0, 127)


def star(x, layers):
    (u,bu),(v,bv),(w,bw) = layers
    left = clipped8(x @ u.T + bu,7)
    right = clipped8(x @ v.T + bv,7,True)
    z = left*right
    dot2 = clipped8(z[...,::2] + z[...,1::2],7,True)
    return clipped8(dot2 @ w.T + bw,7)


class Mix9Head1:
    def __init__(self, path):
        with open(path,"rb") as stream:
            raw=stream.read()
        if raw[:4]==b"\x04\x22\x4d\x18":
            raw=head1_frame(raw)
        if hashlib.sha256(raw).hexdigest()!=RAW_SHA256:
            raise ValueError("Expected the frozen HEAD1 uncompressed network")
        magic,arch,rule,sizes,desc = struct.unpack_from("<5I",raw)
        if (magic,arch)!=(0xacd8cc6a,0x84a071fe ^ ((4<<20)|(8<<14)|(4<<8)|8)) or not (rule&1 and sizes&16384):
            raise ValueError("Wrong network header for the 15x15 freestyle evaluator")
        offset=20+desc
        def take(dtype,shape):
            nonlocal offset
            n=int(np.prod(shape))
            a=np.frombuffer(raw,dtype=dtype,count=n,offset=offset).reshape(shape)
            offset+=a.nbytes
            return a
        # Four consecutive signed 10-bit values occupy exactly five bytes.
        self.codebook=np.empty((2,65536,64),dtype=np.int16)
        for book in self.codebook:
            packed=take("u1",(65536,16,5))
            for j in range(4):
                word=(packed[:,:,j].astype(np.int16) | (packed[:,:,j+1].astype(np.int16)<<8))
                q=(word>>(2*j))&1023
                book[:,j::4]=(q^512)-512
        self.index=take("<u2",(2,SHAPE_COUNT))
        self.kernel=take("<i2",(3,3,32)).astype(np.int32)
        self.conv_bias=take("<i2",(32,)).astype(np.int32)
        def linear(output,input_):
            return take("i1",(output,input_)).astype(np.int32),take("<i4",(output,))
        self.p1=linear(64,64)
        self.p2=linear(528,64)
        self.stars=[(linear(128,64),linear(128,64),linear(64,64)) for _ in range(4)]
        self.v1=linear(64,320)
        self.v2=linear(64,64)
        self.v3=linear(4,64)
        self.pout=take("<f4",(16,))
        self.pb=take("<f4",(1,))[0]
        if offset+44!=len(raw):
            raise ValueError("Network length disagrees with its architecture")
        self.sources,self.borders=line_geometry()

    def feature_map(self, board):
        """board is a 15×15 grid from side-to-move perspective, own=1, other=2."""
        flat=np.empty(226,dtype=np.int32)
        flat[:225]=board.reshape(225)
        flat[225]=0
        shapes=self.borders + flat[self.sources] @ POW3
        f=np.zeros((225,64),dtype=np.int32)
        for d in range(4):
            b=d//2
            f+=self.codebook[b,self.index[b,shapes[d]]]
        f=np.maximum(f.reshape(15,15,64),0)
        # SIMD mulhi rounds each individual input/kernel product toward minus infinity.
        padded=np.zeros((17,17,32),dtype=np.int32)
        padded[1:16,1:16]=f[:,:,:32]<<2
        conv=np.broadcast_to(self.conv_bias,(15,15,32)).copy()
        for y in range(3):
            for x in range(3):
                conv+=(padded[y:y+15,x:x+15]*self.kernel[y,x])>>16
        f[:,:,:32]=np.maximum(conv.astype(np.int16),0)
        return f

    def evaluate(self, board):
        f=self.feature_map(board)
        groups=f.reshape(3,5,3,5,64).sum(axis=(1,3),dtype=np.int32)
        global_input=clipped8(groups.sum(axis=(0,1),dtype=np.int32),8)
        g=clipped8(groups,5).reshape(9,64)
        h=np.empty_like(g)
        for indices,layer in (([0,2,6,8],0),([1,3,5,7],1),([4],2)):
            h[indices]=star(g[indices],self.stars[layer])
        h=h.reshape(3,3,64)
        pairs=(h[:,:2]+h[:,1:]+1)>>1
        q=(pairs[:2]+pairs[1:]+1)>>1
        v=np.concatenate((global_input,star(q.reshape(4,64),self.stars[3]).ravel()))
        for w,b in (self.v1,self.v2):
            v=clipped8(w@v+b,7)
        value=(self.v3[0]@v+self.v3[1])[:3].astype(np.float32)/16384.
        exp=np.exp(value-value.max())
        wdl=exp/exp.sum()
        dynamic=self.p2[0]@clipped8(self.p1[0]@global_input+self.p1[1],7)+self.p2[1]
        w=np.clip(dynamic[:512],-32768,32767).reshape(16,32)
        output=np.maximum(f[:,:,:32]@w.T+(dynamic[512:]<<7),0)
        policy=output.astype(np.float32)@self.pout+self.pb
        return policy,wdl

    def moves(self, moves):
        board=np.zeros((15,15),dtype=np.int32)
        for i,(x,y) in enumerate(moves):
            if not (0<=x<15 and 0<=y<15) or board[y,x]:
                raise ValueError("Illegal stone")
            board[y,x]=1 if i%2==len(moves)%2 else 2
        return self.evaluate(board)
