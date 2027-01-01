"""C-TDWR: Clipped, Tail-Directed Weighted Regression (the team's method) and its weights.

Objective, with r_i = f_i - y_i, D_i = 1[y_i < tau]:

  J = sum_i w_i [1 + (alpha-1) D_i 1(r_i > 0)] r_i^2
      + gamma * sum_i D_i max(0, f_i - tau)^2  +  lambda * ||beta||^2      (intercept free)

J is convex (each term is) and continuously differentiable, but piecewise quadratic, so there is
no single closed form. On a region where the active sets A = {D, r>0} and B = {D, f>tau} are fixed,
completing the square gives a weighted ridge problem with

  c_i = w_i a_i + gamma B_i ,     z_i = (w_i a_i y_i + gamma B_i tau) / c_i ,

which IS closed form. We iterate it (IRLS = generalised Newton) with step halving on J.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.neighbors import KernelDensity
from . import TAU, TAU_C


# ---------------------------------------------------------------- weights
def silverman(y):
    return max(1.06 * np.std(y, ddof=1) * len(y) ** -0.2, 1e-3)


def normalised_density(y, bw_scale=1.0):
    p = np.exp(KernelDensity(bandwidth=bw_scale * silverman(y)).fit(y[:, None]).score_samples(y[:, None]))
    return (p - p.min()) / (p.max() - p.min())


def denseweight(y, alpha, eps=1e-6):
    """Steininger et al. (2021): max(1 - alpha p'(y), eps), normalised to mean one."""
    w = np.maximum(1 - alpha * normalised_density(y), eps)
    return w / w.mean()


def draft_weights(y, lam=1.0, lo=0.5, hi=2.0):
    """Weights of the unreviewed Phase 2 draft, kept only to document their saturation."""
    p = np.exp(KernelDensity(bandwidth=silverman(y)).fit(y[:, None]).score_samples(y[:, None]))
    q = 1 / np.maximum(p, 1e-12)
    q = np.clip(q, *np.quantile(q, [.01, .99]))
    q /= q.mean()
    D = y < TAU
    raw = np.ones_like(y)
    raw[D] = q[D] * (1 + lam * np.clip((TAU - y[D]) / (TAU - TAU_C), 0, 1))
    return np.clip(raw, lo, hi)


def tail_weights(y, wmax=2.0, mix=0.5, bw_scale=1.0):
    """w = 1 for healthy parts; w = 1 + (wmax-1)[mix*rarity + (1-mix)*severity] for defects.

    rarity = 1 - p'(y) in [0,1] (DenseWeight density), severity = clip((tau-y)/(tau-tau_c),0,1).
    Bounded in [1, wmax] by construction: no saturation, no defect weighted below a healthy part."""
    w = np.ones_like(y)
    D = y < TAU
    if wmax > 1 and D.any():
        rar = 1 - normalised_density(y, bw_scale)
        sev = np.clip((TAU - y) / (TAU - TAU_C), 0, 1)
        w[D] += (wmax - 1) * (mix * rar[D] + (1 - mix) * sev[D])
    return w


# ---------------------------------------------------------------- solvers
class _Primal:
    """Weighted ridge on explicit features, unpenalised intercept."""
    def __init__(self, X, lam):
        self.X, self.lam = X, lam

    def solve(self, c, z):
        s = c.sum()
        mx, mz = c @ self.X / s, c @ z / s
        Xc = self.X - mx
        A = (Xc.T * c) @ Xc
        A[np.diag_indices_from(A)] += self.lam
        b = cho_solve(cho_factor(A), Xc.T @ (c * (z - mz)))
        return np.append(b, mz - mx @ b)

    def fitted(self, t):
        return self.X @ t[:-1] + t[-1]

    def penalty(self, t):
        return self.lam * t[:-1] @ t[:-1]


class _Dual:
    """Weighted kernel ridge, f = K a + b, 1'a = 0, penalty lambda a'Ka (representer theorem)."""
    def __init__(self, K, lam):
        self.K, self.lam = K, lam

    def solve(self, c, z):
        A = self.K.copy()
        A[np.diag_indices_from(A)] += self.lam / c
        F = cho_factor(A, check_finite=False)
        u, h = cho_solve(F, np.column_stack([z, np.ones_like(z)]), check_finite=False).T
        b = u.sum() / h.sum()
        return np.append(u - b * h, b)

    def fitted(self, t):
        return self.K @ t[:-1] + t[-1]

    def penalty(self, t):
        return self.lam * t[:-1] @ (self.K @ t[:-1])


def objective(f, y, w, alpha, gamma):
    D = y < TAU
    r = f - y
    a = np.where(D & (r > 0), alpha, 1.0)
    return np.sum(w * a * r**2) + gamma * np.sum(np.where(D, np.maximum(0, f - TAU), 0)**2)


def fit(problem, y, w, alpha=1.0, gamma=0.0, max_iter=100, tol=1e-8):
    """Returns (theta, history of J)."""
    D = y < TAU
    J = lambda t: objective(problem.fitted(t), y, w, alpha, gamma) + problem.penalty(t)
    theta = problem.solve(w, y)
    hist = [J(theta)]
    if alpha == 1.0 and gamma == 0.0:
        return theta, hist
    for _ in range(max_iter):
        f = problem.fitted(theta)
        a = w * np.where(D & (f > y), alpha, 1.0)
        B = gamma * (D & (f > TAU))
        c = a + B
        step = problem.solve(c, (a * y + B * TAU) / c) - theta
        s, new = 1.0, None
        while s > 1e-6:                                   # monotone descent safeguard
            new = J(theta + s * step)
            if new <= hist[-1]:
                break
            s /= 2
        if new is None or new > hist[-1]:
            break
        theta = theta + s * step
        hist.append(new)
        if hist[-2] - new <= tol * max(hist[-2], 1):
            break
    return theta, hist
