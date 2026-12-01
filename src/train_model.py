"""Train per-position models, evaluate them, and save them for explain.py.

    python src/train_model.py            # evaluate + save
    python src/train_model.py --ablate   # also retrain without each factor group (slower)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_pinball_loss

import scoring
from features import FACTOR_GROUPS, FEATURES, INJURY_GROUPS, POSITIONS, build_features
from outlook import fit_scales, horizon_backtest, summarize
from modeling import (PARAM_GRID, eval_mask, make_model, neutral_values, shapley_groups,
                      usable_features, BOOST_MIN, FACTOR_KEY_FEATURE, MIN_AVG)

# ---------------- settings you can tune ----------------
TEST_START = 2025          # train on seasons before this, test on this season and later
STARTERS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "DST": 1}   # lineup slots
ROSTER = {"QB": 2, "RB": 5, "WR": 5, "TE": 2, "K": 2, "DST": 2}     # players owned
N_TRIALS = 200             # random rosters per week and position
MIN_GAP = 3.0              # pairwise test: only pairs whose real scores differ by this much
EFFECT_SAMPLE = 1500       # rows per position used for the factor-effect table
# --------------------------------------------------------


def mae(y, p):
    return float(mean_absolute_error(y, p))


def mae_table(d, cols):
    rows = []
    for pos, grp in list(d.groupby("position")) + [("ALL", d)]:
        row = {"position": pos, "n": len(grp)}
        for name, col in cols.items():
            row[name] = mae(grp["fp"], grp[col])
        row["gain_vs_baseline"] = f"{1 - row['model'] / row['baseline']:.1%}"
        rows.append(row)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def pairwise_accuracy(d, col):
    """For pairs at the same position/week with clearly different real scores,
    how often did `col` rank the higher scorer first?"""
    correct, total = 0.0, 0
    for _, grp in d.groupby(["season", "week", "position"]):
        if len(grp) < 2:
            continue
        a, p = grp["fp"].to_numpy(), grp[col].to_numpy()
        i, j = np.triu_indices(len(a), k=1)
        da, dp = a[i] - a[j], p[i] - p[j]
        m = np.abs(da) >= MIN_GAP
        correct += (np.sign(da[m]) == np.sign(dp[m])).sum() + 0.5 * (dp[m] == 0).sum()
        total += m.sum()
    return correct / total if total else float("nan")


def simulate_rosters(d, pred_col, seed=0):
    """Random rosters; pick starters by model vs baseline vs perfect hindsight."""
    rng = np.random.default_rng(seed)
    res = {pos: dict(model=0.0, baseline=0.0, oracle=0.0, mw=0, bw=0, n=0) for pos in STARTERS}
    for (_, _, pos), grp in d.groupby(["season", "week", "position"]):
        ns, nr = STARTERS[pos], ROSTER[pos]
        if len(grp) < nr:
            continue
        a, p, b = grp["fp"].to_numpy(), grp[pred_col].to_numpy(), grp["baseline"].to_numpy()
        r = res[pos]
        for _ in range(N_TRIALS):
            idx = rng.choice(len(grp), size=nr, replace=False)
            m = a[idx[np.argsort(-p[idx])[:ns]]].sum()
            bs = a[idx[np.argsort(-b[idx])[:ns]]].sum()
            o = a[idx[np.argsort(-a[idx])[:ns]]].sum()
            r["model"] += m; r["baseline"] += bs; r["oracle"] += o
            r["mw"] += m > bs; r["bw"] += bs > m; r["n"] += 1
    rows = []
    for pos, r in res.items():
        if r["n"] == 0:
            continue
        rows.append({"position": pos, "model_pts": r["model"] / r["n"], "baseline_pts": r["baseline"] / r["n"],
                     "best_possible": r["oracle"] / r["n"], "model_vs_best": r["model"] / r["oracle"],
                     "model_wins": r["mw"] / r["n"], "baseline_wins": r["bw"] / r["n"]})
    out = pd.DataFrame(rows)
    total = {"position": "TOTAL"}
    for c in ["model_pts", "baseline_pts", "best_possible"]:
        total[c] = out[c].sum()
    total["model_vs_best"] = total["model_pts"] / total["best_possible"]
    total["model_wins"] = np.nan
    total["baseline_wins"] = np.nan
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


def tune_position(train, pos, val_season):
    """Pick the parameter set with the lowest error on the validation season."""
    tr = train[(train["position"] == pos) & (train["season"] < val_season)]
    va = train[(train["position"] == pos) & (train["season"] == val_season)]
    va = va[eval_mask(va)]
    feats = usable_features(tr)
    scores = []
    for params in PARAM_GRID:
        m = make_model(params).fit(tr[feats], tr["fp"])
        scores.append(mae(va["fp"], m.predict(va[feats])))
    best = int(np.argmin(scores))
    return best, scores


def tune_quantile(train, pos, val_season, q):
    """Pick the parameter set with the lowest pinball (quantile) loss on the validation
    season. Tuned separately from the mean model: a slow learning rate that suits the
    mean can leave a 10th-percentile model stuck near its starting value (every TE
    floor was ~0 when the quantile models reused the mean model's settings)."""
    tr = train[(train["position"] == pos) & (train["season"] < val_season)]
    va = train[(train["position"] == pos) & (train["season"] == val_season)]
    va = va[eval_mask(va)]
    feats = usable_features(tr)
    scores = [mean_pinball_loss(va["fp"], make_model(p, quantile=q).fit(tr[feats], tr["fp"])
                                .predict(va[feats]), alpha=q) for p in PARAM_GRID]
    return int(np.argmin(scores))


HORIZON_ANCHOR_WEEKS = range(2, 16)    # anchor weeks for the multi-week backtest (2-15)
QUANTILES = (0.10, 0.50, 0.90)          # floor, median, ceiling


def fit_bundle(rows, chosen, chosen_q, quantiles=(0.10, 0.90)):
    """Per-position models trained on `rows`, in the format outlook.predict_rows expects."""
    models, feats = {}, {}
    for pos in POSITIONS:
        tr = rows[rows["position"] == pos]
        f = usable_features(tr)
        feats[pos] = f
        models[pos] = {"mean": make_model(chosen[pos]).fit(tr[f], tr["fp"])}
        for q in quantiles:
            models[pos][f"q{int(q * 100)}"] = make_model(chosen_q[pos][q], quantile=q).fit(tr[f], tr["fp"])
    return {"models": models, "features": feats}


def anchors_for(df, seasons):
    """Anchor weeks 2-15 of each season that have been played."""
    last = df.groupby("season")["week"].max()
    return [(int(s), w) for s in seasons for w in HORIZON_ANCHOR_WEEKS if s in last and w <= last[s]]


def horizon_section(df, tables, test_bundle, chosen, chosen_q, val_season):
    """Multi-week backtest: how accurate are projections 1-4 weeks ahead?

    1. Calibration: models trained before the validation season project it 1-4 weeks
       ahead; for each horizon, find how much the floor-to-ceiling range must widen to
       cover real scores as often as next-week ranges do.
    2. Test: the test models (trained before TEST_START) project every anchor week in
       the test seasons; report error and range hit rate per horizon, with and without
       the widening fitted in step 1 (so the reported hit rate is out of sample).
    """
    print(f"\n=== Multi-week horizon backtest (anchor weeks {HORIZON_ANCHOR_WEEKS.start}-"
          f"{HORIZON_ANCHOR_WEEKS.stop - 1}; relevant players) ===")
    val_bundle = fit_bundle(df[df["season"] < val_season], chosen, chosen_q)
    val_bt = horizon_backtest(val_bundle, df, tables, anchors_for(df, [val_season]))
    scales, target = fit_scales(val_bt)
    print(f"Range widening fitted on {val_season} (target: next-week hit rate {target:.0%}): "
          + ", ".join(f"week+{h - 1}: x{s:.2f}" for h, s in scales.items()))

    test_seasons = sorted(s for s in df["season"].unique() if s >= TEST_START)
    test_bt = horizon_backtest(test_bundle, df, tables, anchors_for(df, test_seasons))
    rows = summarize(test_bt, scales)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return {"rows": rows, "scales": {int(h): float(s) for h, s in scales.items()},
            "calibration_season": int(val_season), "calibration_target": float(target),
            "test_seasons": [int(s) for s in test_seasons],
            "anchor_weeks": [HORIZON_ANCHOR_WEEKS.start, HORIZON_ANCHOR_WEEKS.stop - 1]}


def main(ablate=False):
    df, tables = build_features(include_future=False, return_tables=True)
    df = df.dropna(subset=["fp", "fp_roll3"]).reset_index(drop=True)
    train = df[df["season"] < TEST_START]
    test = df[df["season"] >= TEST_START].copy()
    val_season = TEST_START - 1
    print(f"\nScoring: {scoring.SCORING_NAME}")
    print(f"Train rows: {len(train)}   Test rows: {len(test)} (seasons {TEST_START}+)")

    # ---------------- tune + fit per position ----------------
    print(f"\n=== Tuning per position (validation season {val_season}, MAE on relevant players) ===")
    chosen, chosen_q, feats_by_pos, models = {}, {}, {}, {}
    for pos in POSITIONS:
        best, scores = tune_position(train, pos, val_season)
        chosen[pos] = PARAM_GRID[best]
        q_best = {q: tune_quantile(train, pos, val_season, q) for q in QUANTILES}
        chosen_q[pos] = {q: PARAM_GRID[i] for q, i in q_best.items()}
        print(f"{pos:>3}: best config #{best}  val MAE {scores[best]:.3f}  "
              f"(worst {max(scores):.3f})   floor config #{q_best[0.10]}, "
              f"median config #{q_best[0.50]}, ceiling config #{q_best[0.90]}")
        tr = train[train["position"] == pos]
        feats_by_pos[pos] = usable_features(tr)
        models[pos] = {
            "mean": make_model(chosen[pos]).fit(tr[feats_by_pos[pos]], tr["fp"]),
            "q10": make_model(chosen_q[pos][0.10], quantile=0.10).fit(tr[feats_by_pos[pos]], tr["fp"]),
            "q90": make_model(chosen_q[pos][0.90], quantile=0.90).fit(tr[feats_by_pos[pos]], tr["fp"]),
        }

    # global model (one model for everybody) for comparison
    glob = make_model(PARAM_GRID[0]).fit(train[FEATURES], train["fp"])
    test["pred_global"] = glob.predict(test[FEATURES])

    # ---------------- predictions ----------------
    test["baseline"] = test["fp_roll3"]
    for c in ["pred", "q10", "q90", "pred_noinj"]:
        test[c] = np.nan
    for pos in POSITIONS:
        te = test[test["position"] == pos]
        feats = feats_by_pos[pos]
        test.loc[te.index, "pred"] = models[pos]["mean"].predict(te[feats])
        test.loc[te.index, "q10"] = models[pos]["q10"].predict(te[feats])
        test.loc[te.index, "q90"] = models[pos]["q90"].predict(te[feats])
        tr = train[train["position"] == pos]
        f_noinj = usable_features(tr, drop_groups=INJURY_GROUPS)
        m_noinj = make_model(chosen[pos]).fit(tr[f_noinj], tr["fp"])
        test.loc[te.index, "pred_noinj"] = m_noinj.predict(te[f_noinj])
    test["floor"] = test[["q10", "pred"]].min(axis=1)
    test["ceiling"] = test[["q90", "pred"]].max(axis=1)

    cols = {"baseline": "baseline", "global": "pred_global", "model": "pred", "no_injury": "pred_noinj"}
    print("\n=== MAE on ALL test rows (lower is better; baseline = last-3-game average) ===")
    mae_table(test, cols)

    ev = test[eval_mask(test)].copy()
    print(f"\n=== MAE on FILTERED players ({len(ev)} of {len(test)} rows; "
          f"K/DST have no minimum; hurt-teammate backups kept) ===")
    mae_table(ev, cols)

    boosted = test[test["tm_loss_same_higher"] >= BOOST_MIN]
    print(f"\n=== Players with a hurt bigger-scoring teammate at their position ({len(boosted)} rows) ===")
    if len(boosted):
        mae_table(boosted, cols)

    print("\n=== Floor / ceiling: how often the real score lands inside the 10th-90th percentile band "
          "(target 80%) ===")
    rows = []
    for pos, grp in list(ev.groupby("position")) + [("ALL", ev)]:
        inside = ((grp["fp"] >= grp["q10"]) & (grp["fp"] <= grp["q90"])).mean()
        below = (grp["fp"] < grp["q10"]).mean()
        above = (grp["fp"] > grp["q90"]).mean()
        rows.append({"position": pos, "inside_band": f"{inside:.0%}", "below_floor": f"{below:.0%}",
                     "above_ceiling": f"{above:.0%}", "avg_floor": grp["floor"].mean(),
                     "avg_proj": grp["pred"].mean(), "avg_ceiling": grp["ceiling"].mean()})
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    # headline numbers saved with the model (shown in the web app)
    metrics = {
        "test_start": TEST_START,
        "test_mae": mae(ev["fp"], ev["pred"]),
        "baseline_mae": mae(ev["fp"], ev["baseline"]),
        "test_range_coverage": float(((ev["fp"] >= ev["q10"]) & (ev["fp"] <= ev["q90"])).mean()),
    }
    metrics["horizon_backtest"] = horizon_section(
        df, tables, {"models": models, "features": dict(feats_by_pos)}, chosen, chosen_q, val_season)

    # Everything below is also saved in the model bundle ("evaluation") for the app
    evaluation = {
        "train_seasons": [int(train["season"].min()), int(train["season"].max())],
        "validation_season": int(val_season),
        "test_period": {"from": [int(test["season"].min()),
                                 int(test.loc[test["season"] == test["season"].min(), "week"].min())],
                        "to": [int(test["season"].max()),
                               int(test.loc[test["season"] == test["season"].max(), "week"].max())]},
        "rows": {"train": int(len(train)), "test": int(len(test)), "test_relevant": int(len(ev))},
        "relevance_rule": {"min_avg_last3": MIN_AVG, "hurt_teammate_points": BOOST_MIN},
        "error_by_position": {}, "range_by_position": {},
    }
    for pos, grp in list(ev.groupby("position")) + [("ALL", ev)]:
        evaluation["error_by_position"][pos] = {
            "n": int(len(grp)), "model_mae": mae(grp["fp"], grp["pred"]),
            "baseline_mae": mae(grp["fp"], grp["baseline"])}
        evaluation["range_by_position"][pos] = {
            "n": int(len(grp)),
            "inside": float(((grp["fp"] >= grp["q10"]) & (grp["fp"] <= grp["q90"])).mean()),
            "below_floor": float((grp["fp"] < grp["q10"]).mean()),
            "above_ceiling": float((grp["fp"] > grp["q90"]).mean())}

    print("\n=== Start/sit 1a: pairwise accuracy (filtered players) ===")
    pairwise = {}
    for key, label, col in [("baseline", "baseline (rolling avg)", "baseline"),
                            ("global", "global model", "pred_global"),
                            ("no_injury", "model, no injury features", "pred_noinj"),
                            ("model", "per-position model", "pred")]:
        pairwise[key] = float(pairwise_accuracy(ev, col))
        print(f"{label:<28}{pairwise[key]:.1%}")
    evaluation["pairwise"] = {**pairwise, "min_gap": MIN_GAP}

    print(f"\n=== Start/sit 1b: simulated rosters, {N_TRIALS} random rosters per week/position ===")
    print(f"(avg points from starters; slots {STARTERS}; roster sizes {ROSTER})")
    sim_table = simulate_rosters(ev, "pred")
    print(sim_table.round(3).to_string(index=False))
    evaluation["simulated_lineups"] = {
        "trials": N_TRIALS, "starters": STARTERS, "roster": ROSTER,
        "rows": [{k: (None if isinstance(v, float) and np.isnan(v) else
                      (float(v) if isinstance(v, (int, float, np.floating)) else v))
                  for k, v in r.items()} for r in sim_table.to_dict("records")]}

    # ---------------- which factors matter ----------------
    print("\n=== Average effect of each factor on a projection (points, mean |contribution|, filtered test rows) ===")
    eff, direction, eff_n = {}, {}, {}
    for pos in POSITIONS:
        grp = ev[ev["position"] == pos]
        if len(grp) == 0:
            continue
        grp = grp.sample(min(len(grp), EFFECT_SAMPLE), random_state=0)
        feats = feats_by_pos[pos]
        neutral = neutral_values(train[train["position"] == pos], feats)
        _, _, contrib = shapley_groups(models[pos]["mean"], grp, feats, neutral, n_perm=8)
        eff[pos] = contrib.abs().mean()
        eff_n[pos] = int(len(grp))
        # measured direction: rank correlation between the group's key input and its effect
        direction[pos] = {}
        for g in contrib.columns:
            key = FACTOR_KEY_FEATURE.get(g)
            if key not in grp or grp[key].nunique(dropna=True) < 2:
                continue
            pair = pd.DataFrame({"x": grp[key], "c": contrib[g]}).dropna()
            if len(pair) >= 30 and pair["c"].std() > 0:
                direction[pos][g] = float(pair["x"].rank().corr(pair["c"].rank()))
    print(pd.DataFrame(eff).fillna(0).round(2).to_string())
    evaluation["factor_impact"] = {pos: {g: float(v) for g, v in s.items()} for pos, s in eff.items()}
    evaluation["factor_direction"] = direction
    evaluation["factor_key_feature"] = FACTOR_KEY_FEATURE
    evaluation["factor_sample"] = eff_n
    metrics["evaluation"] = evaluation

    if ablate:
        print("\n=== Ablation: filtered-test MAE when a factor group is REMOVED "
              "(positive change = the group was helping) ===")
        full = {pos: mae(ev.loc[ev["position"] == pos, "fp"], ev.loc[ev["position"] == pos, "pred"])
                for pos in POSITIONS}
        rows = []
        for g in FACTOR_GROUPS:
            row = {"removed_group": g}
            tot, n = 0.0, 0
            for pos in POSITIONS:
                tr = train[train["position"] == pos]
                te = ev[ev["position"] == pos]
                f = usable_features(tr, drop_groups=[g])
                m = make_model(chosen[pos]).fit(tr[f], tr["fp"])
                err = mae(te["fp"], m.predict(te[f]))
                row[pos] = err - full[pos]
                tot += (err - full[pos]) * len(te); n += len(te)
            row["ALL"] = tot / n
            rows.append(row)
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    # ---------------- final models: refit on everything and save ----------------
    print("\nRefitting on all data and saving...")
    final, neutral_all, ctx = {}, {}, {}
    for pos in POSITIONS:
        al = df[df["position"] == pos]
        feats = usable_features(al)
        feats_by_pos[pos] = feats
        final[pos] = {"mean": make_model(chosen[pos]).fit(al[feats], al["fp"])}
        for q in QUANTILES:
            final[pos][f"q{int(q * 100)}"] = make_model(chosen_q[pos][q], quantile=q).fit(al[feats], al["fp"])
        neutral_all[pos] = neutral_values(al, feats)
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"models": final, "features": feats_by_pos, "neutral": neutral_all,
                 "scoring": scoring.SCORING_NAME, "params": chosen, "quantile_params": chosen_q,
                 **metrics,
                 "trained_through": (int(df["season"].max()), int(df[df["season"] == df["season"].max()]["week"].max()))},
                "models/model.joblib")
    print("Saved models/model.joblib   (next: streamlit run src/app.py, or python src/explain.py)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate", action="store_true", help="also retrain without each factor group")
    main(ablate=ap.parse_args().ablate)