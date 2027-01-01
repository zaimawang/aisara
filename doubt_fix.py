# AiSara, uncertainty for single rows, version 2026-12-28.
# Required Notice: Copyright (c) 2026 DEEP WADI SDN. BHD.
# You may use this file under the terms in LICENSE.md (PolyForm). It is source-available, not open source.
# Other use needs a paid licence: zaim@aisara.ai
"""Two helpers for the uncertainty of single rows. EngineK itself is not changed.
Fixed: no "layers", no groups. The neighbourhood sizes are tuned on at most 300 single rows; then ALL rows (at most 2000) are used
as known rows with these sizes. Its doubt comes from single rows.
SameEstimate: the estimate of EngineK without change, with the doubt of Fixed."""
import numpy as np
from scipy.spatial.distance import cdist
from krig import Krig, EngineK, rank_inputs, _form
TUNE, FULL = 300, 2000


def _all_rows(k, X, y):
    """Put all rows in a tuned kriging; the neighbourhood sizes stay."""
    t = np.log(y) if k.log else y; Z = (X - k.lo) / k.sc; A = np.column_stack([np.ones(len(t)), Z])
    k.beta = np.linalg.lstsq(A, t, rcond=None)[0] if k.trend == "linear" else np.zeros(A.shape[1]); k.base = A @ k.beta; k.t = t - k.base
    R = _form(cdist(Z / k.ell, Z / k.ell), k.nu); R[np.diag_indices(len(t))] += k.eta; k.Z = Z; k.Rinv = np.linalg.inv(R)
    one = k.Rinv.sum(0); k.denom = one.sum(); k.mu = one @ k.t / k.denom; k.alpha = k.Rinv @ (k.t - k.mu); k.s2 = max((k.t - k.mu) @ k.alpha / len(t), 1e-12)
    k.loo_pred = k.base + k.t - k.alpha / np.diag(k.Rinv); return k


class Fixed:
    def __init__(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); r = np.random.RandomState(0); p = r.permutation(len(y))[:FULL]; X, y = X[p], y[p]
        few = len(y) < 15; s = slice(0, TUNE); best = None
        for cols, pen in [(list(range(X.shape[1])), 1.0)] + ([] if few or X.shape[1] < 2 else [(rank_inputs(X[s], y[s])[:1], 1.05)]):
            k = Krig(X[s][:, cols], y[s], nu=2.5 if few else "auto", trend="auto")
            if k.log and y.min() <= 0: k = Krig(X[s][:, cols], y[s], log=False, nu="auto", trend="auto")
            if len(y) > TUNE: k = _all_rows(k, X[:, cols], y)
            e = np.abs((np.exp(k.loo_pred) if k.log else k.loo_pred) - y).mean() * pen
            if best is None or e < best[0]: best = (e, cols, k)
        _, self.cols, self.k = best

    def predict(self, X, std=False):
        X = np.atleast_2d(X)[:, self.cols]
        return self.k.predict(X, std=std)


class SameEstimate:
    def __init__(self, X, y, engine=None, fixed=None): self.e = engine or EngineK(X, y); self.f = fixed or Fixed(X, y)
    def predict(self, X, std=False): return (self.e.predict(X), self.f.predict(X, std=True)[1]) if std else self.e.predict(X)
