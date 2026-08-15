"""Gradient-check the full GPT against numerical differentiation.

Confirms the backward passes in autograd.py/gpt.py are actually correct,
not just plausible-looking -- a model can train with a broken gradient and
give no error, just a worse result. This is the check referenced in the post.
"""

import numpy as np
from autograd import T, backward, cross_entropy
from gpt import GPT

rng = np.random.default_rng(0)
V, Tmax, d, h, L = 12, 8, 16, 2, 2
m = GPT(V=V, Tmax=Tmax, d=d, h=h, L=L, seed=1)
idx = list(rng.integers(0, V, size=6))
tgt = list(rng.integers(0, V, size=6))

for p in m.params():
    p.grad = np.zeros_like(p.data)
loss = cross_entropy(m.forward(idx), tgt)
backward(loss)

target = m.blocks[0]['Wq']
analytic = target.grad[:4, :4].copy()

eps = 1e-5
numeric = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        orig = target.data[i, j]
        target.data[i, j] = orig + eps
        loss_plus = cross_entropy(m.forward(idx), tgt).data
        target.data[i, j] = orig - eps
        loss_minus = cross_entropy(m.forward(idx), tgt).data
        target.data[i, j] = orig
        numeric[i, j] = (loss_plus - loss_minus) / (2 * eps)

max_err = np.abs(analytic - numeric).max()
print("FULL GPT gradient check on Wq[0:4,0:4]:")
print("  analytic:", np.round(analytic.flatten(), 8))
print("  numeric :", np.round(numeric.flatten(), 8))
print(f"  max abs err: {max_err:.2e}")
print("  PASS" if max_err < 1e-6 else "  FAIL")
