import numpy as np

class T:
    def __init__(self, data, parents=(), op=''):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._back = lambda: None
        self._prev = list(parents)
        self._op = op
    def __repr__(self): return f"T{self.data.shape}"

def _unbroadcast(g, shape):
    while g.ndim > len(shape): g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g.reshape(shape)

def add(a, b):
    out = T(a.data + b.data, (a, b), '+')
    def bk():
        a.grad += _unbroadcast(out.grad, a.data.shape)
        b.grad += _unbroadcast(out.grad, b.data.shape)
    out._back = bk; return out

def mul(a, b):
    out = T(a.data * b.data, (a, b), '*')
    def bk():
        a.grad += _unbroadcast(out.grad * b.data, a.data.shape)
        b.grad += _unbroadcast(out.grad * a.data, b.data.shape)
    out._back = bk; return out

def matmul(a, b):
    out = T(a.data @ b.data, (a, b), '@')
    def bk():
        a.grad += out.grad @ b.data.T
        b.grad += a.data.T @ out.grad
    out._back = bk; return out

def relu(a):
    out = T(np.maximum(0, a.data), (a,), 'relu')
    def bk(): a.grad += (a.data > 0) * out.grad
    out._back = bk; return out

def rows(a, idx):
    out = T(a.data[idx], (a,), 'rows')
    def bk(): np.add.at(a.grad, idx, out.grad)
    out._back = bk; return out

def slice_cols(a, s):
    out = T(a.data[:, s], (a,), 'slice')
    def bk(): a.grad[:, s] += out.grad
    out._back = bk; return out

def cat(ts):
    out = T(np.concatenate([t.data for t in ts], -1), tuple(ts), 'cat')
    def bk():
        i = 0
        for t in ts:
            w = t.data.shape[-1]; t.grad += out.grad[:, i:i+w]; i += w
    out._back = bk; return out

def layernorm(x, g, b, eps=1e-5):
    mu = x.data.mean(-1, keepdims=True); var = x.data.var(-1, keepdims=True)
    inv = 1.0/np.sqrt(var+eps); xh = (x.data-mu)*inv
    out = T(g.data*xh + b.data, (x, g, b), 'ln')
    def bk():
        D = x.data.shape[-1]; dxh = out.grad * g.data
        x.grad += inv*(dxh - dxh.mean(-1,keepdims=True) - xh*(dxh*xh).mean(-1,keepdims=True))
        g.grad += (out.grad*xh).sum(0); b.grad += out.grad.sum(0)
    out._back = bk; return out

def masked_softmax(s, mask):
    z = np.where(mask, s.data, -1e30)
    z = z - z.max(-1, keepdims=True); e = np.exp(z)*mask; p = e/e.sum(-1,keepdims=True)
    out = T(p, (s,), 'sm')
    def bk():
        d = out.grad*p
        s.grad += (d - p*d.sum(-1, keepdims=True))*mask
    out._back = bk; return out

def cross_entropy(logits, targets):
    z = logits.data - logits.data.max(-1, keepdims=True)
    e = np.exp(z); p = e/e.sum(-1, keepdims=True)
    n = len(targets)
    loss = -np.log(p[np.arange(n), targets] + 1e-12).mean()
    out = T(loss, (logits,), 'ce')
    def bk():
        q = p.copy(); q[np.arange(n), targets] -= 1.0
        logits.grad += out.grad * q / n
    out._back = bk; return out

def backward(root):
    topo, seen = [], set()
    def build(v):
        if id(v) in seen: return
        seen.add(id(v))
        for c in v._prev: build(c)
        topo.append(v)
    build(root)
    root.grad = np.ones_like(root.data)
    for v in reversed(topo): v._back()
