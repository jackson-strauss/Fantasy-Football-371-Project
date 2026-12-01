"""Shared modelling helpers: per-position models, tuning grid, factor attribution."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FACTOR_GROUPS, FEATURES

# One representative input per factor group. train_model.py measures how it relates to the
# group's contribution ("higher X goes with a higher / lower projection") so the app can
# report each factor's typical direction from data instead of asserting it.
FACTOR_KEY_FEATURE = {
    "Recent form": "fp_roll6",
    "Usage & role": "snap_pct_roll3",
    "Opportunity quality": "exp_fp_roll6",
    "Matchup": "opp_allowed_avg",
    "Game script": "team_implied",
    "Team offense": "team_plays",
    "Teammate injuries": "tm_loss_same_higher",
    "Own injury status": "own_miss_prob",
    "QB situation": "team_qb_form",
    "Schedule & rest": "rest_days",
    "Weather & venue": "is_home",
    "Age & workload": "age",
}

# ---------------- evaluation filter (who counts as a real start/sit candidate) ----------------
# Minimum average points over the last 3 games. K and DST have no minimum.
MIN_AVG = {"QB": 10.0, "RB": 5.0, "WR": 5.0, "TE": 4.0}
# ...but also keep low-average players when a bigger-scoring teammate at their position is
# hurt (expected points leaving the lineup >= this many)
BOOST_MIN = 8.0

# ---------------- tuning grid (picked per position on a validation season) ----------------
PARAM_GRID = [
    dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=60, l2_regularization=5.0),
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0),
    dict(max_iter=400, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=100, l2_regularization=5.0),
    dict(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=2.0),
    dict(max_iter=500, learning_rate=0.02, max_leaf_nodes=20, min_samples_leaf=40, l2_regularization=3.0),
]


def eval_mask(d):
    meets = d["fp_roll3"] >= d["position"].map(MIN_AVG)      # NaN for K/DST -> False
    boosted = d["tm_loss_same_higher"] >= BOOST_MIN
    free = d["position"].isin(["K", "DST"])
    return meets | boosted | free


def usable_features(train_pos, drop_groups=()):
    """Features that actually vary for this position (drops all-NaN / constant columns)."""
    drop = {f for g in drop_groups for f in FACTOR_GROUPS[g]}
    return [f for f in FEATURES
            if f not in drop and train_pos[f].notna().any() and train_pos[f].nunique(dropna=True) > 1]


def make_model(params, quantile=None):
    kw = dict(params, early_stopping=False, random_state=42)
    if quantile is not None:
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **kw)
    return HistGradientBoostingRegressor(**kw)


def neutral_values(train_pos, feats):
    """What a 'typical' fantasy-relevant player at this position looks like, per feature."""
    rel = train_pos[eval_mask(train_pos)]
    if len(rel) < 200:
        rel = train_pos
    return rel[feats].median()


def shapley_groups(model, X, feats, neutral, groups=FACTOR_GROUPS, n_perm=24, seed=0):
    """Split a prediction into per-factor contributions.

    Start from a "typical player at this position in an average situation" (every
    factor group set to its neutral value) and switch factor groups to the player's
    real values one at a time, in random orders. A group's contribution is the
    average change in the prediction when it is switched on (a Shapley value over
    groups, estimated by sampling orders). Contributions add up exactly to
    (projection - typical baseline).

    Returns (baseline_pred, actual_pred, DataFrame of contributions with one column per group).
    """
    names = [g for g, fs in groups.items() if any(f in feats for f in fs)]
    idx = {g: [feats.index(f) for f in groups[g] if f in feats] for g in names}
    Xv = X[feats].to_numpy(dtype=float)
    neu = neutral[feats].to_numpy(dtype=float)
    N, G = len(Xv), len(names)
    start = Xv.copy()                         # features outside every group stay at their real values
    for g in names:
        start[:, idx[g]] = neu[idx[g]]
    base = model.predict(pd.DataFrame(start, columns=feats))
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(max(1, n_perm // 2)):      # antithetic pairs: an order and its reverse
        p = rng.permutation(G)
        orders += [p, p[::-1]]
    contrib = np.zeros((N, G))
    for p in orders:
        cur, prev = start.copy(), base
        for gi in p:
            cols = idx[names[gi]]
            cur[:, cols] = Xv[:, cols]
            new = model.predict(pd.DataFrame(cur, columns=feats))
            contrib[:, gi] += new - prev
            prev = new
    contrib /= len(orders)
    actual = model.predict(pd.DataFrame(Xv, columns=feats))
    return base, actual, pd.DataFrame(contrib, columns=names, index=X.index)