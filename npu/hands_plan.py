"""Placement and weight streams for the two hand networks on five four-core columns."""
from __future__ import annotations

import types
import numpy as np
import hands as H
import lp_plan as P

def div(a,b):return (a+b-1)//b
def tensor(name,shape):
    _,c,h,w=shape; w=div(w,4)*4;h=div(h,5)*5
    return P.Tensor(name,c,h,w,'blk',div(div(c,8),4),w)

def ident_params(q, inputs):
    shift=int(q['shift']);m=int(q['mult']);s=int(q['skip']);c=inputs
    return dict(w=np.ones((c,1,1,1),np.int16),bias=np.zeros(c,np.int64),mult=np.full(c,m,np.int64),negative=np.full(c,m,np.int64),skip=np.full(c,s,np.int64),skip_negative=np.full(c,s,np.int64),shift=shift,lo=-2048,hi=2047)

class Plan(P.Plan):
    def __init__(self,qnet):
        if (qnet.meta['activation_bits'], qnet.meta['weight_bits']) != (12, 12):
            raise ValueError('hands design requires A12W12 calibration; run npu/hands.py calibrate')
        self.q=qnet;g=qnet.graph;self.tensors={}; self.ops=[]
        prefix = 'palm' if g.model == 'palm' else 'landmark'
        alias={g.input: P.XT}; transpose=g.nodes[0].output[0];alias[transpose]=P.XT
        host=[]
        def alloc(name,shape):
            t=tensor(name,shape);self.tensors[name]=t;alias[name]=t;return t
        for i,n in enumerate(g.nodes):
            if i==0:continue
            if g.model == 'landmark' and i >= 91:break
            if i in g.layers:
                l=g.layers[i];p=qnet.layers[i];cn=g.nodes[l.start]; attr=g.attrs[l.start]
                out=alloc(l.out,g.shapes[l.out]);src=alias[l.x];skip=alias[l.skip] if l.skip else None
                self.ops.append((i,l.start,'conv',cn,attr,p,out,src,skip))
            elif i in g.covered:continue
            elif n.op_type=='MaxPool':
                outname=n.output[0]
                if i+1<len(g.nodes) and g.nodes[i+1].op_type=='Pad':outname=g.nodes[i+1].output[0]
                out=alloc(outname,g.shapes[outname]);alias[n.output[0]]=out
                self.ops.append((i,i,'pool',n,g.attrs[i],None,out,alias[n.input[0]],None))
            elif n.op_type=='Pad':
                continue
            elif n.op_type=='Resize':
                t=alloc(n.output[0],g.shapes[n.output[0]]);host.append((i,alias[n.input[0]],t))
            elif n.op_type=='Add':
                t=alloc(n.output[0],g.shapes[n.output[0]]);p=ident_params(qnet.layers[i],t.c)
                self.ops.append((i,i,'add',n,dict(strides=[1,1],pads=[0,0,0,0],group=t.c),p,t,alias[n.input[0]],alias[n.input[1]]))
            elif n.op_type in ('Transpose','Reshape','Concat'):
                continue
            else:raise ValueError((i,n.op_type))
        self.host=host
        off=0
        for t in self.tensors.values():
            t.off=off;off=div(off+t.bytes+P.G_A,64)*64
        self.s_bytes=off;self.x_bytes=P.X_H*P.X_ROW+P.G_A;self.o_bytes=1024
        self.layers=[]
        for i,start,kind,node,attr,pp,out,src,skip in self.ops:
            if kind=='pool':
                # Plan as dense to collect all source channels; the runtime pool handler selects its channel area.
                cin=src.c; groups=1;k=2;stride=2;pad=(0,0,0,0)
            elif kind=='add':cin=out.c;groups=out.c;k=1;stride=1;pad=(0,0,0,0)
            else:
                sh=g.shapes[node.input[0]];cin=sh[1];groups=attr.get('group',1);k=pp['w'].shape[-1]
                stride=attr['strides'][0];pad=tuple(attr.get('pads',[0]*4))
            source_shape=g.shapes[node.input[0]]
            q=types.SimpleNamespace(name=f'{prefix}_{i:03}',cin=cin,cout=out.c,hin=source_shape[-2],win=source_shape[-1],
                hout=out.h,wout=out.w,k=k,stride=stride,pad=pad,groups=groups,shift=0,skip_mult=0,lo=0,hi=0)
            if pp is not None:
                q.wq=pp['w'];q.bias=pp['bias'];q.mult=pp['mult'];q.shift=int(pp['shift']);q.lo=int(pp['lo']);q.hi=int(pp['hi']);q.neg=pp['negative'];q.skp=pp['skip'];q.skn=pp['skip_negative']
                bound = np.abs(q.wq.astype(np.int64)).sum(axis=(1, 2, 3)) * 2048 + np.abs(q.bias)
                assert int(bound.max()) < 2**31, q.name
            layer=P.Layer(q.name,P.K_MM,q,out,[src],skip);layer.segs=[P.Seg(2 if src is P.XT else 0,src,0)]
            P.plan_layer(layer)
            layer.hands_kind=kind;layer.node=i;layer.wide=False
            if kind!='pool':
                layer.nob=min(layer.nob,3)
                layer.ngroup=div(out.nb,layer.nob)
                layer.nslot_w=layer.ngroup*layer.nchunk
                layer.q.skip_mult=int(skip is not None)
            if kind=='pool':
                # Reuse a weight slot as the per-op control-only trigger for the pool kernel.
                layer.nslot_w=1;layer.ngroup=1;layer.nchunk=1
            self.layers.append(layer)
        w=0
        for l in self.layers:
            l.wbase=w;l.wstride=l.npass*(1+l.nslot_w)*P.SLOT;w+=P.NJ*l.wstride
        self.ctrl_base=w;self.n_entries=0;self.profile=False;self.w_bytes=w

    def weights(self,l):
        def slots(j):
            if l.hands_kind=='pool':return np.zeros((1,P.SLOT),np.uint8)
            q,o=l.q,l.out;wp=P.padded_weights(l);hi,lo=P.split_weights(wp)
            aux=[]
            for a in (q.bias,q.mult,q.neg,q.skp,q.skn):
                v=np.zeros(o.blocks*8,np.int32);v[:q.cout]=a;aux.append(v)
            assert max(np.max(np.abs(a.astype(np.int64))) for a in aux)<2**31
            out=np.zeros((l.nslot_w,P.SLOT),np.uint8)
            for group in range(l.ngroup):
                for kc in range(l.nchunk):
                    slot=out[group*l.nchunk+kc]
                    for sl,w in enumerate((hi,lo)):
                        for b in range(l.nob):
                            local=group*l.nob+b
                            if local>=o.nb:continue
                            bo=j*o.nb+local
                            for ib in range(l.icbc):
                                ig=kc*l.icbc+ib
                                for tap in range(q.k*q.k):
                                    ky,kx=divmod(tap,q.k)
                                    if l.dw:
                                        blk=np.zeros((8,8),np.int8)
                                        blk[np.arange(8),np.arange(8)]=w[bo*8:bo*8+8,0,ky,kx]
                                    else:blk=w[bo*8:bo*8+8,ig*8:ig*8+8,ky,kx].T
                                    at=sl*l.nob*l.icbc*q.k*q.k*64+((b*l.icbc+ib)*q.k*q.k+tap)*64
                                    slot[at:at+64]=blk.reshape(64).view(np.uint8)
                    for b in range(l.nob):
                        local=group*l.nob+b
                        if local>=o.nb:continue
                        bo=j*o.nb+local
                        values=np.concatenate([a[bo*8:bo*8+8] for a in aux]).astype(np.int32)
                        slot[P.SLOT_W+b*160:P.SLOT_W+(b+1)*160]=values.view(np.uint8)
            return out
        result=np.zeros(P.NJ*l.wstride,np.uint8)
        for j in range(P.NJ):
            sw=slots(j)
            for p in range(l.npass):
                ctrl=P.ctrl_object(l,p)
                if l.hands_kind=='pool':ctrl.view(np.int32)[P.F['FLAGS']]|=4
                at=j*l.wstride+p*(1+l.nslot_w)*P.SLOT
                result[at:at+P.SLOT]=ctrl
                result[at+P.SLOT:at+P.SLOT*(1+l.nslot_w)]=sw.reshape(-1)
        return result

class HandsPlan(Plan):
    """Both models share input and scratch buffers; palm outputs are consumed before landmarks overwrite them."""
    def __init__(self):
        self.palm = Plan(H.QNet.load('palm'))
        self.landmark = Plan(H.QNet.load('landmark'))
        self.x_bytes = self.palm.x_bytes
        self.s_bytes = max(self.palm.s_bytes, self.landmark.s_bytes)
        self.o_bytes = 1024
        self.profile = False
        for layer in self.landmark.layers:
            layer.wbase += self.palm.ctrl_base
        self.layers = self.palm.layers + self.landmark.layers
        self.ctrl_base = self.palm.ctrl_base + self.landmark.ctrl_base
        palm = [0] + [sum(l.node < n for l in self.palm.layers) for n in (33, 87, 105)] + [len(self.palm.layers)]
        offset = len(self.palm.layers)
        landmark = [offset] + [offset + sum(l.node < n for l in self.landmark.layers) for n in (5, 19, 51)] + [len(self.layers)]
        self.set_entries(list(zip(palm, palm[1:])) + list(zip(landmark, landmark[1:])))
