# AiSara engine, version 2026-12-28.
# Required Notice: Copyright (c) 2026 DEEP WADI SDN. BHD.
# You may use this file under the terms in LICENSE.md (PolyForm). It is source-available, not open source.
# Other use needs a paid licence: zaim@aisara.ai
"""AiSara with KRIGING inside. Own code (numpy + scipy), no library model.

Krig = ordinary kriging:
- the covariance curve has one RANGE for each input and a NUGGET (the noise); they are learned from the data (maximum likelihood);
- the FORM of the curve is chosen from the data too (nu="auto"): pointed (exponential, good for folds), middle, or smooth;
- the mean is a constant that the data gives (ordinary kriging);
- each prediction comes with its UNCERTAINTY (the kriging standard deviation);
- the model chooses by itself (leave-one-out error, closed form) between the result and the log of the result.
Speed: the table of distances is built one time for a fit; a fit can START from the settings of an earlier fit (start=, maxiter=).

EngineK = the AiSara engine with kriging:
- RANKING of the inputs (the pair method of the engine);
- LAYERS: an early layer is a smooth main effect of the inputs so far; the last layer is free and gets the EXACT values of all inputs;
- SELF-CHECK between three structures (the layers, one layer on all inputs, one layer on the top-ranked input alone): the same 5 folds,
  each structure fitted again without the held-out rows;
- prev= : keep the structure of an earlier engine and start each layer from its settings (a fast refit);
- the uncertainty comes from the last layer.

LIMITS: limits(X, 0.95) gives the estimate with a lower and an upper limit that are CORRECTED on held-out rows
(cross-conformal, scaled errors). The first call makes 5 to 10 more fits; later calls are fast. The estimate does not change.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

FORMS = (0.5, 1.5, 2.5)          # pointed (exponential), middle, smooth
ONE, TOP, LAYERS = "one layer, all inputs", "one layer, top input", "layers"      # the three structures of the engine


def _form(r, nu):
    if nu == 0.5:
        return np.exp(-r)
    if nu == 1.5:
        d = np.sqrt(3.0) * r
        return (1 + d) * np.exp(-d)
    d = np.sqrt(5.0) * r
    return (1 + d + d * d / 3) * np.exp(-d)


def _corr(A, B, ell, nu=2.5):
    return _form(np.sqrt((((A[:, None, :] - B[None, :, :]) / ell) ** 2).sum(-1)), nu)


class Krig:
    name = "AiSara kriging"
    has_std = True

    def __init__(self, X, y, log="auto", nu=2.5, eta_min=1e-6, start=None, maxiter=40, trend="const", groups=None):
        X = np.atleast_2d(np.asarray(X, float)); y = np.asarray(y, float)
        self.eta_min = eta_min
        # groups: rows that come from ONE outcome (for example all frames of one ball flight). The held-out check then holds out the whole
        # group. Without this, copies of the held-out row stay in the data and the check is too good (overfitting).
        self.blocks = None if groups is None else [np.where(np.asarray(groups) == g)[0] for g in np.unique(groups)]
        self.lo, self.sc = X.min(0), np.ptp(X, 0) + 1e-12
        self.Z = (X - self.lo) / self.sc
        self.D2 = (self.Z[:, None, :] - self.Z[None, :, :]) ** 2            # the table of distances: one time for this fit
        logs = [False] + ([True] if (log in ("auto", True) and y.min() > 0) else [])
        if log is False:
            logs = [False]
        # TREND: "const" = the model goes back to the mean far from the data; "linear" = it follows a straight-line trend there
        # (regression kriging). "auto" = both are tried; the trend is kept unless the constant is more than 2% better on held-out points.
        A1 = np.column_stack([np.ones(len(y)), self.Z])
        # FEWER VARIANTS (speed): the trend is chosen FIRST, with the middle curve form only (a full search for each trend). Then the
        # other curve forms are tried for the winning trend only, each with a short search that starts from the settings found.
        forms = list(FORMS) if nu == "auto" else [nu]
        f0 = 1.5 if nu == "auto" else nu
        best = None
        for lg in logs:
            t0 = np.log(y) if lg else y

            def score(tr, form, st, mi):
                beta = np.linalg.lstsq(A1, t0, rcond=None)[0] if tr == "linear" else np.zeros(A1.shape[1])
                base = A1 @ beta
                fit = self._fit(t0 - base, form, st, mi)
                pred = base + self._held(fit)                                       # held-out prediction, closed form
                err = np.abs((np.exp(pred) if lg else pred) - y).mean() * (1.02 if tr == "const" and trend == "auto" else 1.0)
                return (err, lg, form, fit, tr, beta, base)

            cand = [score(tr, f0, start, maxiter) for tr in (("const", "linear") if trend == "auto" else (trend,))]
            win = min(cand, key=lambda c: c[0])
            for form in forms:
                if form != f0:
                    c = score(win[4], form, win[3]["theta"], 10)
                    if c[0] < win[0]:
                        win = c
            if best is None or win[0] < best[0]:
                best = win
        self.loo, self.log, self.nu, f, self.trend, self.beta, self.base = best
        self.__dict__.update(f)
        del self.D2
        self.importance = (1 / self.ell) / (1 / self.ell).sum()               # a short range = an important input
        self.loo_pred = self.base + self._held(self.__dict__)

    def _held(self, f):
        """The prediction for each row when it (or its whole group) is held out. Closed form, no new fit."""
        if self.blocks is None:
            return f["t"] - f["alpha"] / np.diag(f["Rinv"])
        out = np.empty(len(f["t"]))
        for idx in self.blocks:
            out[idx] = f["t"][idx] - np.linalg.solve(f["Rinv"][np.ix_(idx, idx)], f["alpha"][idx])
        return out

    def _R(self, ell, eta, nu):
        R = _form(np.sqrt((self.D2 / (ell * ell)).sum(-1)), nu)
        R[np.diag_indices_from(R)] += eta
        return R

    def _nll(self, p, t, nu):
        """The likelihood AND its exact gradient in one pass (speed: the search needs no trial steps)."""
        d = self.Z.shape[1]; n = len(t); ell, eta = np.exp(p[:d]), np.exp(p[d])
        S = self.D2 / (ell * ell)                          # n x n x d
        r = np.sqrt(S.sum(-1))
        if nu == 0.5:
            e = np.exp(-r); R = e.copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                G = np.where(r > 0, e / r, 0.0)            # G = -f'(r) / r
        elif nu == 1.5:
            e = np.exp(-np.sqrt(3.0) * r); R = (1 + np.sqrt(3.0) * r) * e; G = 3.0 * e
        else:
            q = np.sqrt(5.0) * r; e = np.exp(-q); R = (1 + q + q * q / 3) * e; G = (5.0 / 3.0) * (1 + q) * e
        R[np.diag_indices_from(R)] += eta
        try:
            c = cho_factor(R, lower=True)
        except Exception:
            return 1e10, np.zeros(d + 1)
        Rinv = cho_solve(c, np.eye(n))
        Ri1 = Rinv.sum(1); mu = (Ri1 @ t) / Ri1.sum()
        res = t - mu; a = Rinv @ res; q2 = max(float(res @ a), 1e-300)
        val = n * np.log(q2 / n) + 2 * np.log(np.diag(c[0])).sum()
        W = Rinv - (n / q2) * np.outer(a, a)               # d(val) = sum(W * dR)
        WG = W * G
        grad = np.empty(d + 1)
        grad[:d] = np.einsum("ij,ijk->k", WG, S)           # d R / d log(range_k) = G * S_k
        grad[d] = eta * np.trace(W)                        # d R / d log(nugget) = nugget * I
        return val, grad

    def _fit(self, t, nu, start, maxiter):
        d = self.Z.shape[1]; n = len(t)
        bounds = [(np.log(0.05), np.log(10.0))] * d + [(np.log(self.eta_min), np.log(1.0))]
        if start is not None and len(start) == d + 1:
            starts = [np.clip(np.asarray(start, float), [b[0] for b in bounds], [b[1] for b in bounds])]
        else:
            starts = [np.array([np.log(0.3)] * d + [np.log(max(1e-2, self.eta_min))]), np.array([np.log(2.0)] * d + [np.log(max(1e-4, self.eta_min))])]
        best = None
        for s in starts:
            try:
                res = minimize(self._nll, s, args=(t, nu), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter})
                if best is None or res.fun < best.fun:
                    best = res
            except Exception:
                pass
        p = best.x if best is not None else starts[0]
        ell, eta = np.exp(p[:d]), np.exp(p[d])
        R = self._R(ell, eta, nu)
        Rinv = np.linalg.inv(R); one = np.ones(n)
        mu = (one @ Rinv @ t) / (one @ Rinv @ one); alpha = Rinv @ (t - mu)
        s2 = ((t - mu) @ alpha) / n
        return dict(t=t, ell=ell, eta=eta, Rinv=Rinv, mu=mu, alpha=alpha, s2=max(s2, 1e-12), denom=one @ Rinv @ one, theta=p)

    def predict(self, X, std=False):
        Zs = (np.atleast_2d(np.asarray(X, float)) - self.lo) / self.sc
        k = _corr(Zs, self.Z, self.ell, self.nu)
        m = self.mu + k @ self.alpha + self.beta[0] + Zs @ self.beta[1:]
        if not std:
            return np.exp(m) if self.log else m
        Rk = k @ self.Rinv
        var = self.s2 * (1 + self.eta - (Rk * k).sum(1) + (1 - Rk.sum(1)) ** 2 / self.denom)
        s = np.sqrt(np.maximum(var, 1e-12))
        return (np.exp(m), np.exp(m) * s) if self.log else (m, s)


def rank_inputs(X, y):
    """The ranking of the engine: each pair of inputs gets a straight-line fit; an input is important when its pairs fit well."""
    d = X.shape[1]
    if d < 2:
        return [0]
    Z = (X - X.min(0)) / (np.ptp(X, 0) + 1e-12); score = np.zeros(d); cnt = np.zeros(d)
    for i in range(d):
        for j in range(i + 1, d):
            A = np.column_stack([Z[:, i], Z[:, j], np.ones(len(y))])
            r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; s = float(r @ r)
            score[[i, j]] += s; cnt[[i, j]] += 1
    return list(np.argsort(score / cnt))


class EngineK:
    name = "AiSara engine with kriging"
    has_std = True

    def __init__(self, X, y, log="auto", nu="auto", prev=None, trend="auto", groups=None, max_rows=300, structure=None):
        X = np.atleast_2d(np.asarray(X, float)); y = np.asarray(y, float)
        self.trend_opt = trend; self.groups = groups
        self.rows_in = len(y); self.max_rows = max_rows; self._raw = (X, y, groups); self._cal = None
        if groups is None and len(y) > max_rows:
            # CELLS (speed with large data): the rows are put in max_rows cells (k-means on the scaled inputs); a cell holds the mean
            # inputs and the mean result of its rows. The kriging works on the cells, so its time no longer grows with the rows.
            from scipy.cluster.vq import kmeans2
            Zs = (X - X.min(0)) / (np.ptp(X, 0) + 1e-12)
            _, lab = kmeans2(Zs, max_rows, minit="++", seed=0)
            cnt = np.bincount(lab, minlength=max_rows); keep = cnt > 0
            X = np.stack([np.bincount(lab, weights=X[:, j], minlength=max_rows) for j in range(X.shape[1])], 1)[keep] / cnt[keep, None]
            y = np.bincount(lab, weights=y, minlength=max_rows)[keep] / cnt[keep]
        self.Xfit, self.yfit = X, y; self._cell = None if len(y) == self.rows_in else (np.cumsum(keep) - 1)[lab]
        if prev is not None:
            self._refit(X, y, prev)
        elif structure is not None:                                                 # a given structure and a given log: no selection
            self.log = bool(log is True and y.min() > 0); self.structure = structure; self.scores = {}
            t = np.log(y) if self.log else y
            self.perm = rank_inputs(X, t)
            self.layers = self._build(X, t, structure, 2.5 if len(y) < 15 else nu, groups)
        else:
            self._select(X, y, log, nu)
        self.forms = [l.nu for _, l in self.layers]
        last = self.layers[-1][1]
        held = self._early(X) + last.loo_pred
        self.loo = float(np.abs((np.exp(held) if self.log else held) - y).mean())   # the held-out error of the engine, in the units of the result
        if prev is None and self.structure in self.scores:
            self.loo = self.scores[self.structure]                                  # the fair 5-fold error replaces the leave-one-out value

    def _early(self, X):
        return sum(l.predict(X[:, c]) for c, l in self.layers[:-1]) if len(self.layers) > 1 else 0.0

    def _refit(self, X, y, prev):
        """Fast: the same structure as prev; each layer starts from the settings of prev."""
        self.log, self.perm, self.structure = prev.log, prev.perm, prev.structure
        t = np.log(y) if self.log else y
        self.layers = []; res = t.copy()
        for cols, old in prev.layers:
            layer = Krig(X[:, cols], res, log=False, nu=old.nu, eta_min=old.eta_min, start=old.theta, maxiter=8, trend=old.trend, groups=self.groups)
            self.layers.append((cols, layer)); res = res - layer.predict(X[:, cols])

    def _select(self, X, y, log, nu):
        d = X.shape[1]; few = len(y) < 15
        if log == "auto":
            log = bool(y.min() > 0) and Krig(X, y, log=True, groups=self.groups).loo < Krig(X, y, log=False, groups=self.groups).loo
        self.log = bool(log)
        t = np.log(y) if self.log else y
        back = (lambda v: np.exp(v)) if self.log else (lambda v: v)
        self.perm = rank_inputs(X, t)
        nu1 = 2.5 if few else nu
        names = [ONE] + ([TOP, LAYERS] if d > 1 and not few else [])
        self.scores = {}                                                          # the held-out error of each structure
        if len(names) > 1:
            # FAIR CHECK: the SAME 5 folds for every structure; in each fold ALL of it (ranking, early layers, trend,
            # ranges) is fitted again without the held-out rows.
            unit = np.arange(len(y)) if self.groups is None else np.unique(np.asarray(self.groups), return_inverse=True)[1]
            k = min(5, int(unit.max()) + 1)
            fold = (np.random.RandomState(100).permutation(int(unit.max()) + 1) % k)[unit]
            if k > 1:
                for name in names:
                    p = np.zeros(len(y))
                    for f in range(k):
                        tr, te = fold != f, fold == f
                        g = None if self.groups is None else np.asarray(self.groups)[tr]
                        p[te] = sum(l.predict(X[te][:, c]) for c, l in self._build(X[tr], t[tr], name, nu1, g))
                    self.scores[name] = float(np.abs(back(p) - y).mean())
        # 5% handicap for the top input alone: prefer all inputs on a tie
        self.structure = min(self.scores, key=lambda n: self.scores[n] * (1.05 if n == TOP else 1.0)) if self.scores else ONE
        self.layers = self._build(X, t, self.structure, nu1, self.groups)

    def _build(self, X, t, name, nu, groups):
        """One structure fitted on these rows: a list of (input columns, layer)."""
        d = X.shape[1]
        if name == ONE:                                                           # one layer on all inputs
            return [(list(range(d)), Krig(X, t, log=False, nu=nu, trend=self.trend_opt, groups=groups))]
        perm = rank_inputs(X, t)
        if name == TOP:                                                           # one layer on the top-ranked input alone
            return [(perm[:1], Krig(X[:, perm[:1]], t, log=False, nu=nu, trend=self.trend_opt, groups=groups))]
        layers = []; res = t.copy()                                               # the layers: smooth main effects, then a free last layer
        for i in range(d):
            cols = perm[:i + 1]
            layer = Krig(X[:, cols], res, log=False, nu=2.5, eta_min=0.05, groups=groups) if i < d - 1 else Krig(X[:, cols], res, log=False, nu=nu, trend=self.trend_opt, groups=groups)
            layers.append((cols, layer)); res = res - layer.predict(X[:, cols])
        return layers

    def predict(self, X, std=False):
        X = np.atleast_2d(np.asarray(X, float))
        m = self._early(X)
        c, last = self.layers[-1]
        if not std:
            m = m + last.predict(X[:, c]); return np.exp(m) if self.log else m
        lm, ls = last.predict(X[:, c], std=True); m = m + lm
        return (np.exp(m), np.exp(m) * ls) if self.log else (m, ls)

    def weights(self, X):
        """The weight of each known case in each estimate. The weights of one estimate add up to 1, and
        estimate = sum(weight * result of the known case). If the engine uses the logarithm, this is true for the logarithms."""
        def share(l, cols, Q):                                                       # one layer: weights on ITS targets
            n = len(l.Z); Zq = (Q[:, cols] - l.lo) / l.sc; k = _corr(Zq, l.Z, l.ell, l.nu); r1 = l.Rinv.sum(0) / l.denom
            W = k @ l.Rinv; W = W + np.outer(1 - W.sum(1), r1)                       # ordinary kriging
            if l.trend == "linear":
                B = np.linalg.pinv(np.column_stack([np.ones(n), l.Z])); A1 = np.column_stack([np.ones(n), l.Z])
                W = W - (W @ A1) @ B + np.column_stack([np.ones(len(Zq)), Zq]) @ B
            return W
        X = np.atleast_2d(np.asarray(X, float)); left = np.eye(len(self.yfit)); out = 0.0
        for cols, l in self.layers:                                                  # each layer learns what the layers before it left
            out = out + share(l, cols, X) @ left
            left = left - share(l, cols, self.Xfit) @ left
        if self._cell is None:
            return out
        return out[:, self._cell] / np.bincount(self._cell)[self._cell]              # a cell is the mean of its rows: equal shares

    def _calibrate(self):
        """Held-out errors divided by the stated uncertainty, from 5 parts of the rows that the user gave (not of the cells)."""
        X, y, groups = self._raw
        unit = np.arange(len(y)) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
        n = int(unit.max()) + 1; k = min(5, n)
        if k < 2:
            raise ValueError("limits() needs two or more separate cases")
        fold = (np.random.RandomState(200).permutation(n) % k)[unit]
        make = lambda A, b, name, g: EngineK(A, b, log=self.log, trend=self.trend_opt, groups=g, max_rows=self.max_rows, structure=name)
        z = np.empty(len(y))
        for f in range(k):
            tr, te = fold != f, fold == f
            g = None if groups is None else np.asarray(groups)[tr]
            m = make(X[tr], y[tr], self.structure, g)
            w = m if self.structure == ONE else make(X[tr], y[tr], ONE, g)         # the width: one layer on all inputs
            z[te] = np.abs(m.predict(X[te]) - y[te]) / w.predict(X[te], std=True)[1]
        width = self if self.structure == ONE else make(X, y, ONE, groups)
        self._cal = (np.sort(z), width)

    def limits(self, X, level=0.95):
        """The estimate, the lower limit and the upper limit. About level (for example 0.95) of new results must be inside."""
        if self._cal is None:
            self._calibrate()
        z, width = self._cal
        q = z[min(len(z), int(np.ceil((len(z) + 1) * level))) - 1]
        m = self.predict(X); h = q * width.predict(X, std=True)[1]; lo, hi = m - h, m + h
        y = self._raw[1]
        if np.isin(y, (0, 1)).all():                                                # yes/no: a result is never outside 0 to 1
            lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
        return m, lo, hi
