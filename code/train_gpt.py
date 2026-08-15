import numpy as np, time
from autograd import *
from gpt import GPT

text = ("to be or not to be that is the question whether tis nobler in the mind to suffer "
        "the slings and arrows of outrageous fortune or to take arms against a sea of troubles ") * 12
chars = sorted(set(text)); V=len(chars)
stoi={c:i for i,c in enumerate(chars)}; itos={i:c for c,i in stoi.items()}
data=np.array([stoi[c] for c in text])

BLK=24
m=GPT(V=V,Tmax=BLK,d=64,h=4,L=2,seed=3)
P=m.params(); nP=sum(p.data.size for p in P)
print(f'vocab={V}  params={nP:,}  block={BLK}')

lr=0.02; mom={id(p):np.zeros_like(p.data) for p in P}
rng=np.random.default_rng(0)
t0=time.time(); hist=[]
for step in range(2500):
    i=rng.integers(0,len(data)-BLK-1)
    idx=data[i:i+BLK]; tgt=data[i+1:i+BLK+1]
    for p in P: p.grad=np.zeros_like(p.data)
    loss=cross_entropy(m.forward(list(idx)), list(tgt))
    backward(loss); hist.append(loss.data)
    for p in P:
        np.clip(p.grad,-1,1,out=p.grad)
        mom[id(p)]=0.9*mom[id(p)]+p.grad
        p.data-=lr*mom[id(p)]
    if step%500==0:
        print(f'  step {step:>4}  loss {np.mean(hist[-50:]):.4f}')
print(f'  final       loss {np.mean(hist[-50:]):.4f}   ({time.time()-t0:.0f}s)')
print(f'  uniform baseline = ln({V}) = {np.log(V):.4f}')

def gen(prompt,n=60,temp=0.5):
    ids=[stoi[c] for c in prompt]
    for _ in range(n):
        lg=m.forward(ids[-BLK:]).data[-1]/temp
        p=np.exp(lg-lg.max()); p/=p.sum()
        ids.append(int(rng.choice(len(p),p=p)))
    return ''.join(itos[i] for i in ids)
print()
print('generated (temp 0.5):')
print(' ',repr(gen('to be or ')))
