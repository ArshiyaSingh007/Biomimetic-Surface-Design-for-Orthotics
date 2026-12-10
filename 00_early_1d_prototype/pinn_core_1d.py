import numpy as np

rng = np.random.default_rng(42)

class TanhMLP:
    """Small 1-hidden-layer tanh MLP, 1D input -> 1D output.
    Implements exact analytic 0th/1st/2nd derivatives w.r.t. the scalar input,
    since no autodiff library (torch/jax) is available in this environment."""
    def __init__(self, n_hidden=16):
        self.n_hidden = n_hidden
        self.w1 = rng.normal(0, 1.0, n_hidden)
        self.b1 = rng.normal(0, 1.0, n_hidden)
        self.w2 = rng.normal(0, 1.0, n_hidden) / np.sqrt(n_hidden)
        self.b2 = np.array(0.0)

    def params(self):
        return np.concatenate([self.w1, self.b1, self.w2, [self.b2]])

    def set_params(self, p):
        n = self.n_hidden
        self.w1 = p[0:n]
        self.b1 = p[n:2*n]
        self.w2 = p[2*n:3*n]
        self.b2 = p[3*n]

    def forward_derivs(self, x):
        """x: (M,) array. Returns N, N', N'' each (M,)."""
        z = np.outer(x, self.w1) + self.b1          # (M,n)
        h = np.tanh(z)                                # (M,n)
        dh = self.w1 * (1 - h**2)                     # (M,n)
        d2h = -2 * (self.w1**2) * h * (1 - h**2)       # (M,n)
        N = h @ self.w2 + self.b2
        dN = dh @ self.w2
        d2N = d2h @ self.w2
        return N, dN, d2N


def numeric_grad(loss_fn, params, eps=1e-5):
    grad = np.zeros_like(params)
    base = loss_fn(params)
    for i in range(len(params)):
        p2 = params.copy()
        p2[i] += eps
        lp = loss_fn(p2)
        p2[i] -= 2 * eps
        lm = loss_fn(p2)
        grad[i] = (lp - lm) / (2 * eps)
    return grad, base


def train_adam(model, loss_fn, epochs=600, lr=0.02, verbose_every=100, log=None):
    params = model.params()
    m = np.zeros_like(params); v = np.zeros_like(params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        grad, loss_val = numeric_grad(lambda p: loss_fn(p), params)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * (grad ** 2)
        mhat = m / (1 - b1 ** t)
        vhat = v / (1 - b2 ** t)
        params = params - lr * mhat / (np.sqrt(vhat) + eps)
        if log is not None and (t % verbose_every == 0 or t == 1):
            log.append((t, loss_val))
    model.set_params(params)
    return model
