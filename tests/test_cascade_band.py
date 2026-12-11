import numpy as np
from sklearn.metrics import f1_score

from pig.eval.thresholds import threshold_at_fpr
from pig.models.cascade import CascadeDetector
from pig.models.rules import RuleDetector


def test_band_found_for_polarized_scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(400, int), np.ones(500, int)]
    logit = np.where(y == 1, rng.normal(10, 3, 900), rng.normal(4, 3, 900))
    fast = 1 / (1 + np.exp(-logit))
    slow = np.where(y == 1, rng.uniform(0.6, 1.0, 900), rng.uniform(0.0, 0.4, 900))
    t = threshold_at_fpr(y, fast, 0.02)
    fast_f1 = f1_score(y, (fast >= t).astype(int))
    cas = CascadeDetector(RuleDetector(), RuleDetector())
    info = cas.fit_band(fast, slow, y, max_share=0.3, max_fpr=0.02)
    assert 0.05 < info["val_slow_share"] <= 0.3
    assert info["val_f1"] > fast_f1
