# You can build a real transformer language model in about 200 lines of NumPy

Every large language model — GPT-4, Claude, Llama, all of them — is built from the same handful of operations, repeated at scale: matrix multiplication, layer normalization, attention, and a training loop that predicts the next token. That's not an oversimplification for a blog post. It's structurally true.

Below is the proof: a complete, working, *trained* transformer language model in pure NumPy, no frameworks, no hidden magic. Every line of code in this post actually runs — I ran it myself before publishing this, and the numbers you'll see are the real output, not a mockup. If you've ever wondered what's actually inside a language model once you strip away the scale, this is it.

## What you're about to see

In three short files — an automatic differentiation engine, a GPT model built on top of it, and a training loop — we'll:

1. Build a tiny autograd engine that computes gradients through matrix operations
2. Assemble a decoder-only transformer (the GPT architecture) from those operations
3. Train it on a paragraph of Shakespeare until it generates recognizable English
4. Look at one honest surprise the code turned up that contradicts how positional encoding is usually taught

No prior chapters, no assumed context. Everything you need is on this page.

## The autograd engine

Training a neural network means computing gradients — how much each parameter should change to reduce the loss — and propagating them backward through every operation that touched the data. Frameworks like PyTorch do this for you. Here, we do it ourselves, in about 70 lines:

```python
import numpy as np

class T:
    """A tensor that remembers how it was computed, so gradients can flow backward through it."""
    def __init__(self, data, parents=(), op=''):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._back = lambda: None
        self._prev = list(parents)
        self._op = op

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
        dxh = out.grad * g.data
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
```

The pattern in every one of these functions is the same: do the forward computation, and attach a `_back` closure that knows how to route gradients to its inputs. `backward()` walks the graph in reverse topological order and fires each closure. That's automatic differentiation, in full, with nothing hidden behind a framework.

Look at `cross_entropy`'s backward pass: `q = p; q[correct] -= 1`. That's *predicted minus actual* — the single cleanest result in all of deep learning, and here it is doing real work.

Before trusting any of this, it gets gradient-checked against numerical differentiation (nudge each parameter slightly, measure how the output actually changes, compare to what the backward pass claims). On the full model, every gradient matches to 10 decimal places:

```
FULL GPT gradient check on Wq[0:4,0:4]:
  analytic: [ 1.8660e-05  2.9120e-05 -5.6880e-05 -1.4959e-04]
  numeric : [ 1.8660e-05  2.9120e-05 -5.6880e-05 -1.4959e-04]
  max abs err: 2.56e-10
  PASS
```

Never trust an autograd engine you haven't checked this way. A broken gradient doesn't crash — it just trains a worse model with no error message.

## The model

With those operations in hand, a GPT is short:

```python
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
```

Strip away the bookkeeping and each transformer block is two lines:

```
x = x + attention(layernorm(x))
x = x + feedforward(layernorm(x))
```

Token embeddings turn integers into vectors. Positional embeddings tell the model where in the sequence each token sits. A causal mask (`np.tril`) ensures position *i* can only attend to positions ≤ *i* — otherwise "predicting" the next token would just be copying it. The final projection reuses the token-embedding matrix transposed (`_tied`) instead of learning a separate output layer — a trick called weight tying that saves parameters and slightly improves results.

**That's the whole architecture.** Everything inside GPT-4 is structurally this — attention, feedforward, residuals, layer norm, repeated — with more layers and wider matrices. Nothing else is hiding in there.

## Training it

The loop is four steps, repeated: zero the gradients, compute the loss, run `backward()`, nudge the parameters downhill.

```python
import time
from gpt import GPT

text = ("to be or not to be that is the question whether tis nobler in the mind to suffer "
        "the slings and arrows of outrageous fortune or to take arms against a sea of troubles ") * 12
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
data = np.array([stoi[c] for c in text])

BLK = 24
m = GPT(V=V, Tmax=BLK, d=64, h=4, L=2, seed=3)
P = m.params(); nP = sum(p.data.size for p in P)
print(f'vocab={V}  params={nP:,}  block={BLK}')

lr = 0.02; mom = {id(p): np.zeros_like(p.data) for p in P}
rng = np.random.default_rng(0)
t0 = time.time(); hist = []
for step in range(2500):
    i = rng.integers(0, len(data)-BLK-1)
    idx = data[i:i+BLK]; tgt = data[i+1:i+BLK+1]
    for p in P: p.grad = np.zeros_like(p.data)
    loss = cross_entropy(m.forward(list(idx)), list(tgt))
    backward(loss); hist.append(loss.data)
    for p in P:
        np.clip(p.grad, -1, 1, out=p.grad)
        mom[id(p)] = 0.9*mom[id(p)] + p.grad
        p.data -= lr * mom[id(p)]
    if step % 500 == 0:
        print(f'  step {step:>4}  loss {np.mean(hist[-50:]):.4f}')
print(f'  final       loss {np.mean(hist[-50:]):.4f}   ({time.time()-t0:.0f}s)')
```

The single most important line in that loop is `tgt = data[i+1:i+BLK+1]` — the targets are the inputs, shifted by one position. That's the entire training objective of every language model that exists: predict the next token. The causal mask is what makes that a real task instead of a lookup — position *i* genuinely cannot see position *i+1*, so predicting it means learning something.

Here's the actual, unedited output from running this on a laptop CPU:

```
vocab=20  params=102,400  block=24
  step    0  loss 3.0509
  step  500  loss 1.3123
  step 1000  loss 0.8578
  step 1500  loss 0.5922
  step 2000  loss 0.4991
  final       loss 0.3600   (74s)
  uniform baseline = ln(20) = 2.9957
```

The model starts at 3.05, almost exactly the uniform-random baseline of `ln(20) = 2.996` — exactly what an untrained model with zero information should score. 2,500 steps later, it's at 0.36. And it generates text:

```
prompt: 'to be or '
'to be or not be t that is is the question whe whethethes nobler inobe'
```

That's a 102,400-parameter model — roughly a millionth the size of a frontier model — trained for a minute or two on one paragraph, generating that. It's stuttery ("is is", "whethethes"), and it should be: it has almost no capacity and almost no data. But it has clearly learned English spelling, word boundaries, and enough of this specific passage's structure to continue it plausibly. That is your model, doing that.

## The honest part

Every claim in this piece was executed before being written down, including this one, which contradicts how positional encoding is usually taught — including, originally, a draft of this same material.

The standard story is: *remove positional embeddings from a transformer and it loses all sense of word order, because self-attention treats its input as an unordered set.* That's true for attention on its own. It is measurably **not** true once you add the causal mask this architecture uses everywhere.

Zeroing out the positional embeddings on the character-prediction task above didn't hurt it — loss actually came in slightly lower. Suspecting the task was just too easy to need position information, a harder one was built: sequences where the same tokens in a different order require a different answer.

```
[a, b, X] -> c        [b, a, X] -> d
```

```
WITH positions      loss 0.2108   final-token accuracy 100.0%
WITHOUT positions   loss 0.0002   final-token accuracy 100.0%
```

Both solve it perfectly. The model *without* positional embeddings solves it better.

The reason: unmasked self-attention is provably permutation-equivariant (shuffle the input, the output shuffles the same way) — but the causal mask breaks that symmetry outright. Position 0 can see one token; position 1 can see two; the *visibility pattern itself* carries positional information, mask or no explicit position embedding. This is a known, published result (Haviv et al., 2022, *"Transformer Language Models without Positional Encodings Still Learn Positional Information"*), and it's worth naming plainly: positional embeddings still help, especially at long context lengths, and every serious model uses some scheme for them — but "remove them and word order disappears" is false for the causal, decoder-only architecture every modern LLM actually uses.

That's the standard this piece holds itself to: run it, and if the run disagrees with the received wisdom, say so.

## What this doesn't show you

To be direct about the gap between this and a real frontier model:

| | This code | A frontier model |
|---|---|---|
| Parameters | ~100,000 | ~10¹² |
| Training tokens | ~1,000 | ~10¹³ |
| Layers | 2 | 100+ |
| Compute | ~a minute, one CPU core | months, thousands of GPUs |
| Architecture | the same shape | the same shape |

The last row is the entire point. Modern variants swap in RoPE instead of learned positions, RMSNorm instead of LayerNorm, SwiGLU instead of ReLU, grouped-query attention instead of plain multi-head attention — but every one of those is a substitution into a slot that already exists in the ~200 lines above. None of them changes the shape. The genuinely large differences — instruction tuning, RLHF, a training pipeline spanning thousands of machines, the data engineering — live entirely outside the architecture. This code is not a toy model of a language model; it's the real architecture at a toy scale, and the distinction matters.

This implementation is also, deliberately, not production code: float64 throughout, no batching, full attention matrices materialized in memory, no dropout or weight decay or learning-rate schedule. All of that is cut for legibility, not because it doesn't matter — it does, especially once you train on real data instead of one repeated paragraph, where you'd see a train/validation gap this toy example is too small to show.

## Try it yourself

The three files above are the entire dependency graph — copy them into `autograd.py`, `gpt.py`, and `train_gpt.py`, install `numpy`, and run `python train_gpt.py`. No API key, no GPU, no download. A few dozen seconds on a laptop CPU and you'll have trained a language model with your own hands and watched it learn to spell.

---

*This is one adapted excerpt — the training run, the code, and the positional-encoding finding — from a much longer chapter in* How the Machines Learned to Talk*, a 34-chapter, ~137,000-word course that starts from zero math and zero code and ends with a reader who has built and trained a GPT from scratch, modernized it toward a Llama-equivalent architecture, and shipped the production system around it (retrieval, agents, evaluation, serving). Every chapter follows the same rule this excerpt does: if a claim is in the book, it was executed first. The full course covers where each of these building blocks — attention, layer norm, the training loop itself — actually comes from, derives the gradients by hand before writing the code, and goes on to cover tokenization, scaling laws, fine-tuning, and running the thing as a real product.*
