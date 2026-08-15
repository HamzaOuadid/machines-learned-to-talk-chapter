import numpy as np
from autograd import *

class GPT:
    def __init__(self, V, Tmax, d, h, L, seed=0):
        rng = np.random.default_rng(seed)
        s = lambda *sh: T(rng.normal(size=sh)*0.02)
        self.V, self.Tmax, self.d, self.h, self.L = V, Tmax, d, h, L
        self.wte = s(V, d); self.wpe = s(Tmax, d)
        self.blocks = []
        for _ in range(L):
            self.blocks.append(dict(
                ln1g=T(np.ones(d)), ln1b=T(np.zeros(d)),
                Wq=s(d,d), Wk=s(d,d), Wv=s(d,d), Wo=s(d,d),
                ln2g=T(np.ones(d)), ln2b=T(np.zeros(d)),
                W1=s(d,4*d), b1=T(np.zeros(4*d)), W2=s(4*d,d), b2=T(np.zeros(d))))
        self.lnfg = T(np.ones(d)); self.lnfb = T(np.zeros(d))

    def params(self):
        ps = [self.wte, self.wpe, self.lnfg, self.lnfb]
        for b in self.blocks: ps += list(b.values())
        return ps

    def forward(self, idx):
        n = len(idx); mask = np.tril(np.ones((n, n), bool))
        x = add(rows(self.wte, idx), T(self.wpe.data[:n]))
        for p in self.blocks:
            xn = layernorm(x, p['ln1g'], p['ln1b'])
            Q, K, V = matmul(xn, p['Wq']), matmul(xn, p['Wk']), matmul(xn, p['Wv'])
            dh = self.d // self.h; heads = []
            for i in range(self.h):
                sl = slice(i*dh, (i+1)*dh)
                q, k, v = slice_cols(Q, sl), slice_cols(K, sl), slice_cols(V, sl)
                sc = _scores(q, k, dh)
                heads.append(matmul(masked_softmax(sc, mask), v))
            x = add(x, matmul(cat(heads), p['Wo']))
            hn = layernorm(x, p['ln2g'], p['ln2b'])
            ff = add(matmul(relu(add(matmul(hn, p['W1']), p['b1'])), p['W2']), p['b2'])
            x = add(x, ff)
        x = layernorm(x, self.lnfg, self.lnfb)
        return _tied(x, self.wte)

def _scores(q, k, dh):
    out = T(q.data @ k.data.T / np.sqrt(dh), (q, k), 'sc')
    def bk():
        q.grad += out.grad @ k.data / np.sqrt(dh)
        k.grad += out.grad.T @ q.data / np.sqrt(dh)
    out._back = bk; return out

def _tied(x, wte):
    out = T(x.data @ wte.data.T, (x, wte), 'tied')
    def bk():
        x.grad += out.grad @ wte.data
        wte.grad += out.grad.T @ x.data
    out._back = bk; return out
