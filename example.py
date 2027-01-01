# AiSara example. Required Notice: Copyright (c) 2026 DEEP WADI SDN. BHD. Terms: LICENSE.md (PolyForm).
"""Learn from 50 rows, then estimate new rows with limits."""
import numpy as np
from krig import EngineK

rng = np.random.RandomState(0)
f = lambda X: np.sin(3 * X[:, 0]) + X[:, 1] ** 2          # the hidden rule
X, X_new = rng.rand(50, 3), rng.rand(200, 3)
y, truth = f(X), f(X_new)

model = EngineK(X, y)
estimate = model.predict(X_new)
middle, low, high = model.limits(X_new, 0.95)

print("average error of AiSara:       ", round(float(np.abs(estimate - truth).mean()), 4))
print("average error of a plain mean: ", round(float(np.abs(y.mean() - truth).mean()), 4))
print("real results inside the limits:", round(100 * float(((truth >= low) & (truth <= high)).mean())), "%")
