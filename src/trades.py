"""Rest-of-season (ROS) value, trade analysis, roster holes and a trade finder.

Pure functions on plain inputs, so league data can plug in later:

* weekly: DataFrame with one row per (player_id, week), as returned by
  predict_week.predict_weeks: player_id, player_display_name, position, team, week,
  horizon, is_bye, projected, median, floor, ceiling and (optionally) ease, matchup.
* status: {player_id: injury / roster status text for the current week}; "" = healthy.
* Roster(name, player_ids): any team. Rosters come from pasted lists today and from a
  league sync later.
* slots: lineup slots, e.g. lineup.DEFAULT_SLOTS.

Everything here is an ESTIMATE. Ranges come from simulating each player's weekly
outcome from their floor (10th percentile), median and ceiling (90th percentile),
treating players and weeks as independent. Nothing here predicts whether another
manager would accept a trade.

Accuracy weighting (documented in ros_weights): later weeks are less certain, so
their points count for less in ROS value. Week h of the span (h = 1 for the upcoming
week) gets weight w_h = MAE(h = 1) / MAE(h), using the average errors measured by the
horizon backtest in train_model.py. Weights never increase with distance (running
minimum), and past the longest measured horizon the error is extended with the
least-squares slope of the measured errors (never negative). Unweighted totals are
always reported alongside.

Verdicts: "Favors you" when you come out ahead in more than 60% of simulated seasons,
"Favors them" below 40%, "Roughly even" in between. They include a trade-market premium
(see POSITION_PREMIUM): the best players at the most valuable positions (RB, WR, then TE,
QB, K/DST) cost more than their projected points, so receiving one is charged and sending
one is credited.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from lineup import SLOT_LABELS, eligible_positions, recommend_lineup
from strategy import Simulation

N_SIMS = 2000

# Roster statuses that mean the player won't play for the foreseeable future
INACTIVE_STATUSES = {"Injured reserve", "Practice squad", "Released", "Retired", "Suspended",
                     "Exempt"}
# Injury-report designations that mean the player misses the upcoming game
MISS_THIS_WEEK = ("Out", "Doubtful")

# Verdict thresholds: share of simulated outcomes in which the trade favors you.
# Between them (40-60%) the trade is "roughly even".
FAVORS_YOU_P, FAVORS_THEM_P = 0.60, 0.40

# Trade-market premium: the best players at the most valuable positions cost more than
# their projected points. price = ROS value x (1 + POSITION_PREMIUM[pos] x elite), where
# elite = ((PREMIUM_DEPTH - rank + 1) / PREMIUM_DEPTH) ** 2 for the player's rank at their
# position (1 for the #1 player, ~0.69 for #5, ~0.29 for #12, 0 outside the top
# PREMIUM_DEPTH). These are judgment calls, not measured; edit them here.
POSITION_PREMIUM = {"RB": 0.50, "WR": 0.50, "TE": 0.30, "QB": 0.20, "K": 0.05, "DST": 0.05}
PREMIUM_DEPTH = 24

# Packages: a fair price pays at least the target's trade price but overpays by no more
# than this share of it; packages must add at least MIN_PACKAGE_GAIN points per week to you.
OVERPAY_TOLERANCE = 0.25
MIN_PACKAGE_GAIN = 0.5
# "Buy low / sell high": actual minus expected points per game (last 6 games) and
# last-3-games average minus the model's projection, both in fantasy points
STREAK_OVER_EXPECTED, STREAK_VS_PROJECTION = 3.0, 4.0


@dataclass(frozen=True)
class Roster:
    name: str
    player_ids: tuple


# ---------------------------------------------------------------------------
# Weights and availability
# ---------------------------------------------------------------------------
def ros_weights(horizon_rows, horizons):
    """{horizon: weight} from the horizon backtest rows ({"horizon", "mae"}).
    See the module docstring. Without measurements every week counts fully."""
    measured = {int(r["horizon"]): float(r["mae"]) for r in (horizon_rows or []) if r.get("mae")}
    if 1 not in measured:
        return {int(h): 1.0 for h in horizons}
    hs = np.array(sorted(measured))
    errs = np.array([measured[h] for h in hs])
    slope = max(float(np.polyfit(hs, errs, 1)[0]), 0.0) if len(hs) > 1 else 0.0
    weights, running = {}, 1.0
    for h in sorted(int(h) for h in horizons):
        err = measured.get(h, measured[hs.max()] + slope * (h - hs.max()) if h > hs.max() else None)
        if err is None:
            err = measured[1]
        running = min(running, measured[1] / err)
        weights[h] = round(float(running), 4)
    return weights


def unavailable_weeks(status, weeks, ir_return_after=None):
    """{player_id: (set of weeks they're out, reason)} from current statuses.

    Out / Doubtful on the latest report: misses the first week only.
    Injured reserve and other inactive roster statuses: out for every week by default
    (we don't know return dates); with ir_return_after=N, IR players are assumed back
    after N weeks.
    """
    weeks = sorted(weeks)
    out = {}
    for pid, s in (status or {}).items():
        if not isinstance(s, str) or not s:
            continue
        if s in INACTIVE_STATUSES:
            if s == "Injured reserve" and ir_return_after is not None:
                out[pid] = (set(weeks[:ir_return_after]),
                            f"{s}: assumed back after {ir_return_after} weeks")
            else:
                out[pid] = (set(weeks), f"{s}: assumed out for the rest of the span")
        elif s.startswith(MISS_THIS_WEEK):
            out[pid] = ({weeks[0]}, f"{s}: assumed to miss week {weeks[0]} only")
    return out


def value_table(weekly, status=None, weights=None, end_week=None, ir_return_after=None):
    """One row per player-week with what counts toward ROS value.

    Adds: playing (not on bye and not ruled out), out_reason, weight, points (projection
    when playing, else 0) and weighted (points x weight).
    """
    t = weekly.copy()
    if end_week is not None:
        t = t[t["week"] <= end_week]
    weeks = sorted(t["week"].unique())
    if "horizon" not in t:
        t["horizon"] = t["week"] - min(weeks) + 1
    out = unavailable_weeks(status, weeks, ir_return_after)
    t["is_bye"] = t["is_bye"].fillna(False).astype(bool) if "is_bye" in t else t["projected"].isna()
    t["out"] = [w in out.get(p, (set(),))[0] for p, w in zip(t["player_id"], t["week"])]
    t["out_reason"] = [out[p][1] if p in out and w in out[p][0] else ""
                       for p, w in zip(t["player_id"], t["week"])]
    t["playing"] = ~t["is_bye"] & ~t["out"] & t["projected"].notna()
    # recommend_lineup never starts rows with available == False (byes, ruled out)
    t["available"] = t["playing"]
    t["points"] = np.where(t["playing"], t["projected"].fillna(0.0), 0.0)
    w = weights or {}
    t["weight"] = t["horizon"].map(lambda h: w.get(int(h), 1.0)).astype(float)
    t["weighted"] = t["points"] * t["weight"]
    return t.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Simulated outcomes (for every range in this module)
# ---------------------------------------------------------------------------
class OutcomeDraws:
    """Simulated points for every playing player-week, from the existing Simulation
    (split normal from floor / median / ceiling). Common random numbers: the same draws
    are reused for every lineup, so comparisons aren't affected by simulation noise."""

    def __init__(self, table, n_sims=N_SIMS, seed=7):
        playing = table[table["playing"]]
        keyed = pd.DataFrame({
            "player_id": playing["player_id"].astype(str) + "|" + playing["week"].astype(str),
            "median": playing["median"].fillna(playing["projected"]),
            "floor": playing["floor"].fillna(playing["projected"]),
            "ceiling": playing["ceiling"].fillna(playing["projected"]),
        })
        self.sim = Simulation(keyed, n_sims=n_sims, seed=seed) if len(keyed) else None
        self.n_sims = n_sims
        self.weight = dict(zip(table["week"], table["weight"]))

    def total(self, pairs, weighted=True):
        """Simulated sum over (player_id, week) pairs, one value per simulation."""
        out = np.zeros(self.n_sims, dtype=np.float64)
        if self.sim is None:
            return out
        for pid, week in pairs:
            col = self.sim.col.get(f"{pid}|{week}")
            if col is not None:
                out += self.sim.samples[:, col] * (self.weight.get(week, 1.0) if weighted else 1.0)
        return out


def interval(samples, lo=10, hi=90):
    return float(np.percentile(samples, lo)), float(np.percentile(samples, hi))


def elite_factor(rank, depth=PREMIUM_DEPTH):
    """1 for the best player at a position, falling steeply to 0 past `depth`."""
    return max(0.0, (depth - rank + 1) / depth) ** 2


def add_trade_prices(ros):
    """Add pos_rank, premium and price (trade-market value) to a FULL ros_values table.
    Ranks must be computed across all players, so don't call this on a subset."""
    out = ros.copy()
    out["pos_rank"] = out.groupby("position")["ros"].rank(ascending=False, method="first").astype(int)
    rate = out["position"].map(POSITION_PREMIUM).fillna(0.0)
    out["premium"] = out["ros"].clip(lower=0) * rate * out["pos_rank"].map(elite_factor)
    out["price"] = out["ros"] + out["premium"]
    return out


def premium_map(ros):
    """{player_id: premium points} from a table returned by add_trade_prices."""
    return dict(zip(ros["player_id"], ros["premium"])) if "premium" in ros else {}


# ---------------------------------------------------------------------------
# 1. Rest-of-season value per player
# ---------------------------------------------------------------------------
def ros_values(table, draws=None, player_ids=None):
    """Per player: ROS value (accuracy-weighted sum of projected points), unweighted
    sum, games counted, bye and out weeks, and a 10th-90th percentile range."""
    t = table if player_ids is None else table[table["player_id"].isin(set(player_ids))]
    rows = []
    for pid, g in t.groupby("player_id", sort=False):
        first = g.iloc[0]
        played = g[g["playing"]]
        r = {"player_id": pid, "player_display_name": first.get("player_display_name"),
             "position": first.get("position"), "team": first.get("team"),
             "ros": float(g["weighted"].sum()), "ros_unweighted": float(g["points"].sum()),
             "games": int(len(played)),
             "per_game": float(played["points"].mean()) if len(played) else 0.0,
             "bye_weeks": [int(w) for w in g.loc[g["is_bye"], "week"]],
             "out_weeks": [int(w) for w in g.loc[g["out"], "week"]],
             "out_reason": next((x for x in g["out_reason"] if x), "")}
        if draws is not None:
            r["ros_floor"], r["ros_ceiling"] = interval(
                draws.total(zip(played["player_id"], played["week"])))
        rows.append(r)
    return pd.DataFrame(rows).sort_values("ros", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Lineups re-optimized every week, and the trade analyzer
# ---------------------------------------------------------------------------
def slot_labels(slots):
    """["RB", "RB", "FLEX"] -> ["RB1", "RB2", "FLEX"] (numbers only when repeated)."""
    total = {s: list(slots).count(s) for s in slots}
    seen, out = {}, []
    for s in slots:
        seen[s] = seen.get(s, 0) + 1
        name = SLOT_LABELS.get(s, s)
        out.append(f"{name}{seen[s]}" if total[s] > 1 else name)
    return out


class LineupEvaluator:
    """Best lineup every week for any set of players (cached by roster)."""

    def __init__(self, table, slots):
        self.table, self.slots = table, list(slots)
        self.weeks = sorted(table["week"].unique())
        self.by_week = {w: g for w, g in table.groupby("week")}
        self._cache = {}

    def starters(self, player_ids):
        """DataFrame: week, slot, slot_label, player_id, player, position, points, weight."""
        key = frozenset(player_ids)
        if key in self._cache:
            return self._cache[key]
        rows = []
        for w in self.weeks:
            g = self.by_week[w]
            g = g[g["player_id"].isin(key)]
            if g.empty:
                st = pd.DataFrame({"slot": self.slots})
            else:
                st, _ = recommend_lineup(g, self.slots, score="points")
            labels = slot_labels(st["slot"].tolist())
            weight = float(self.by_week[w]["weight"].iloc[0])
            for lab, (_, s) in zip(labels, st.iterrows()):
                pid = s.get("player_id")
                empty = not isinstance(pid, str) or s.get("player_display_name") == "(empty)"
                rows.append({"week": w, "slot": s["slot"], "slot_label": lab,
                             "player_id": None if empty else pid,
                             "player": None if empty else s.get("player_display_name"),
                             "position": None if empty else s.get("position"),
                             "points": 0.0 if empty else float(s["points"]), "weight": weight})
        out = pd.DataFrame(rows)
        self._cache[key] = out
        return out

    def value(self, player_ids):
        """Accuracy-weighted lineup points over the span."""
        st = self.starters(player_ids)
        return float((st["points"] * st["weight"]).sum())

    def per_week(self, player_ids):
        st = self.starters(player_ids)
        return st.groupby("week")["points"].sum()


def lineup_samples(starters, draws):
    """Simulated weighted lineup totals for fixed weekly starters."""
    filled = starters.dropna(subset=["player_id"])
    return draws.total(zip(filled["player_id"], filled["week"]))


def verdict(net_samples):
    """"Favors you" / "Favors them" / "Roughly even" from simulated net value
    (your gain minus theirs). Uses the share of outcomes in which you come out ahead."""
    p = float((net_samples > 0).mean())
    if p >= FAVORS_YOU_P:
        label = "Favors you"
    elif p <= FAVORS_THEM_P:
        label = "Favors them"
    else:
        label = "Roughly even"
    lo, hi = interval(net_samples)
    return {"label": label, "p_you_ahead": p, "net_low": lo, "net_high": hi,
            "net_mean": float(np.mean(net_samples))}


def _side(evaluator, draws, before_ids, after_ids):
    """Change in one team's re-optimized lineup from a trade."""
    b, a = evaluator.starters(before_ids), evaluator.starters(after_ids)
    total_w = float(b.groupby("week")["weight"].first().sum())
    delta_samples = lineup_samples(a, draws) - lineup_samples(b, draws)
    weekly = pd.DataFrame({"before": evaluator.per_week(before_ids),
                           "after": evaluator.per_week(after_ids)})
    weekly["change"] = weekly["after"] - weekly["before"]
    slots = (a.groupby("slot_label", sort=False)["points"].mean()
             - b.groupby("slot_label", sort=False)["points"].mean()).rename("change")
    slots = pd.DataFrame({
        "before": b.groupby("slot_label", sort=False)["points"].mean(),
        "after": a.groupby("slot_label", sort=False)["points"].mean(),
        "change": slots}).reindex(slot_labels(evaluator.slots))
    change = evaluator.value(after_ids) - evaluator.value(before_ids)
    lo, hi = interval(delta_samples)
    return {"change": change, "per_week": change / total_w if total_w else 0.0,
            "low": lo, "high": hi, "per_week_low": lo / total_w if total_w else 0.0,
            "per_week_high": hi / total_w if total_w else 0.0,
            "weekly": weekly, "slots": slots, "samples": delta_samples,
            "starters_before": b, "starters_after": a}


def _empty_slots(evaluator, ids):
    st = evaluator.starters(ids)
    empty = st[st["player_id"].isna()]
    return set(zip(empty["week"].astype(int), empty["slot_label"]))


def _holes_created(evaluator, before_ids, after_ids):
    """Lineup slots that are empty after the trade but were filled before it."""
    new = sorted(_empty_slots(evaluator, after_ids) - _empty_slots(evaluator, before_ids))
    return [f"no eligible player for {lab} in week {w}" for w, lab in new]


def analyze_trade(my, give, get, table, slots, draws, partner=None, status=None,
                  evaluator=None, premiums=None):
    """Estimate a trade's effect by re-optimizing lineups every week with and without it.

    my / partner: Roster. give: player ids you send; get: player ids you receive.
    When the partner's roster is unknown, their side is approximated from the raw
    ROS value of the players exchanged (flagged in the result).
    premiums: {player_id: trade-market premium in points} (see add_trade_prices). The
    verdict charges you the premium of players you get and credits the premium of
    players you give, so elite players at valuable positions cost more.
    """
    ev = evaluator or LineupEvaluator(table, slots)
    give, get = list(give), list(get)
    mine_before = list(my.player_ids)
    mine_after = [p for p in mine_before if p not in set(give)] + get
    me = _side(ev, draws, mine_before, mine_after)

    if partner is not None:
        theirs_before = list(partner.player_ids)
        theirs_after = [p for p in theirs_before if p not in set(get)] + give
        them = _side(ev, draws, theirs_before, theirs_after)
        them["approximate"] = False
    else:
        values = ros_values(table, None, give + get).set_index("player_id")["ros"]
        sent = sum(values.get(p, 0.0) for p in give)
        received = sum(values.get(p, 0.0) for p in get)
        played = table[table["playing"]]
        samples = (draws.total(zip(played.loc[played["player_id"].isin(give), "player_id"],
                                   played.loc[played["player_id"].isin(give), "week"]))
                   - draws.total(zip(played.loc[played["player_id"].isin(get), "player_id"],
                                     played.loc[played["player_id"].isin(get), "week"])))
        total_w = float(table.groupby("week")["weight"].first().sum())
        lo, hi = interval(samples)
        them = {"change": sent - received, "per_week": (sent - received) / total_w,
                "low": lo, "high": hi, "samples": samples, "approximate": True,
                "per_week_low": lo / total_w, "per_week_high": hi / total_w}

    premiums = premiums or {}
    paid = sum(premiums.get(p, 0.0) for p in get)
    received_premium = sum(premiums.get(p, 0.0) for p in give)
    n_weeks = int(table["week"].nunique()) or 1
    premium = {"get": {p: premiums.get(p, 0.0) for p in get if premiums.get(p, 0.0) > 0},
               "give": {p: premiums.get(p, 0.0) for p in give if premiums.get(p, 0.0) > 0},
               "net": received_premium - paid, "net_per_week": (received_premium - paid) / n_weeks}
    result = {"me": me, "them": them, "premium": premium,
              "verdict": verdict(me["samples"] - them["samples"] + premium["net"]),
              "warnings": trade_warnings(give, get, table, status, ev, mine_before, mine_after)}
    return result


def trade_warnings(give, get, table, status, evaluator, mine_before, mine_after):
    names = table.drop_duplicates("player_id").set_index("player_id")["player_display_name"]
    warnings = []
    for pid in get:
        s = (status or {}).get(pid, "")
        if s in INACTIVE_STATUSES:
            warnings.append(f"{names.get(pid, pid)} is on {s.lower()}: treated as out for the "
                            "rest of the span unless you change the IR setting.")
        elif isinstance(s, str) and s.startswith(MISS_THIS_WEEK):
            warnings.append(f"{names.get(pid, pid)} is listed {s} on the latest injury report.")
        elif isinstance(s, str) and s.startswith("Questionable"):
            warnings.append(f"{names.get(pid, pid)} is questionable this week.")
    for pid in give:
        s = (status or {}).get(pid, "")
        if s in INACTIVE_STATUSES:
            warnings.append(f"You'd send {names.get(pid, pid)}, who is on {s.lower()}: the "
                            "other manager may see little value.")
    holes = _holes_created(evaluator, mine_before, mine_after)
    if holes:
        warnings.append("This trade leaves your lineup short: " + "; ".join(holes[:4])
                        + (f" (and {len(holes) - 4} more)" if len(holes) > 4 else "") + ".")
    return warnings


# ---------------------------------------------------------------------------
# 3. Roster holes, surplus, trade targets and packages
# ---------------------------------------------------------------------------
def surplus_players(my, evaluator, ros):
    """Each rostered player's standalone ROS value, what your lineup would lose without
    them (marginal value), and how often they start. Surplus = valuable players your
    lineup barely needs (high ROS value, low marginal value)."""
    ids = list(my.player_ids)
    base = evaluator.value(ids)
    st = evaluator.starters(ids)
    n_weeks = st["week"].nunique()
    starts = st.dropna(subset=["player_id"]).groupby("player_id")["week"].nunique()
    ros = ros.set_index("player_id")
    rows = []
    for pid in ids:
        if pid not in ros.index:
            continue
        lost = base - evaluator.value([p for p in ids if p != pid])
        r = ros.loc[pid]
        rows.append({"player_id": pid, "player_display_name": r["player_display_name"],
                     "position": r["position"], "ros": r["ros"],
                     "price": r["price"] if "price" in r else r["ros"], "marginal": lost,
                     "start_share": float(starts.get(pid, 0)) / n_weeks if n_weeks else 0.0,
                     "surplus": r["ros"] - lost})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["is_surplus"] = (df["start_share"] < 0.5) & (df["ros"] > 0)
    return df.sort_values(["is_surplus", "surplus"], ascending=[False, False]).reset_index(drop=True)


def trade_capacity(surplus, n_weeks):
    """Rough per-week trade price your surplus could buy: 110% of your best surplus
    player's price plus half of your second-best (a 2-for-1 usually pays less than face
    value). Prices include the positional premium when available."""
    col = "price" if "price" in surplus else "ros"
    s = surplus[surplus["is_surplus"]].sort_values(col, ascending=False)[col].tolist() if len(surplus) else []
    if not s or not n_weeks:
        return 0.0
    return (1.1 * s[0] + (0.5 * s[1] if len(s) > 1 else 0.0)) / n_weeks


def roster_holes(my, evaluator, ros, candidates, capacity_per_week):
    """Your weakest lineup slots: the gap (points per week) between who starts there and
    the best realistic alternative: a player not on your roster, eligible for the slot,
    whose trade price per week (ROS value plus positional premium) is within what your
    surplus could buy. Gaps are measured in projected points, not price."""
    st = evaluator.starters(list(my.player_ids))
    n_weeks = st["week"].nunique() or 1
    by_slot = st.groupby("slot_label", sort=False).agg(
        slot=("slot", "first"), current=("points", "mean"),
        starter=("player", lambda s: s.mode().iloc[0] if s.notna().any() else "(empty)"))
    pool = ros[ros["player_id"].isin(set(candidates)) & ~ros["player_id"].isin(set(my.player_ids))]
    pool = pool.assign(per_week=pool["ros"] / n_weeks)
    price = pool["price"] if "price" in pool else pool["ros"]
    realistic = pool[price / n_weeks <= max(capacity_per_week, 0.0)]
    rows = []
    for label, r in by_slot.iterrows():
        eligible = realistic[realistic["position"].isin(eligible_positions(r["slot"]))]
        best = eligible.sort_values("per_week", ascending=False).head(1)
        alt = float(best["per_week"].iloc[0]) if len(best) else np.nan
        rows.append({"slot_label": label, "slot": r["slot"], "starter": r["starter"],
                     "current": float(r["current"]), "best_alternative": (
                         best["player_display_name"].iloc[0] if len(best) else None),
                     "alternative": alt,
                     "gap": (alt - float(r["current"])) if len(best) else 0.0})
    return pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)


def streak_hint(ctx):
    """Cautious buy-low / sell-high hint from how far recent scoring is from the model's
    expectation. ctx: dict with fp_roll3, projected, fp_over_exp_roll6."""
    roll3, proj, over = (ctx.get("fp_roll3"), ctx.get("projected"), ctx.get("fp_over_exp_roll6"))
    if roll3 is None or proj is None or pd.isna(roll3) or pd.isna(proj):
        return None
    over = 0.0 if over is None or pd.isna(over) else float(over)
    gap = float(roll3) - float(proj)
    if over >= STREAK_OVER_EXPECTED and gap >= STREAK_VS_PROJECTION:
        return ("Sell high?", f"Has averaged {roll3:.1f} points over the last 3 games, more than "
                f"their chances usually produce (about {over:.1f} points a game above expectation "
                f"lately). The model expects about {proj:.1f} next week. Other managers may value "
                "the recent run, so their trade value could be higher than their outlook. Streaks "
                "sometimes continue, so treat this as a hint, not a rule.")
    if over <= -STREAK_OVER_EXPECTED and gap <= -STREAK_VS_PROJECTION:
        return ("Buy low?", f"Has averaged only {roll3:.1f} points over the last 3 games, less "
                f"than their chances usually produce (about {-over:.1f} points a game below "
                f"expectation lately). The model expects about {proj:.1f} next week. Their trade "
                "value may be lower than their outlook. Slumps sometimes continue, so treat this "
                "as a hint, not a rule.")
    return None


def schedule_next(table, pid, n=4):
    """Average matchup ease over the player's next n games (1 = easiest) and a label."""
    g = table[(table["player_id"] == pid) & ~table["is_bye"]].sort_values("week").head(n)
    if "ease" not in g or g["ease"].dropna().empty:
        return None, ""
    e = float(g["ease"].mean())
    return e, ("Easy" if e >= 2 / 3 else "Tough" if e <= 1 / 3 else "Neutral")


def role_note(ctx):
    desc = ctx.get("tm_inj_desc")
    if not isinstance(desc, str) or not desc:
        return ""
    vt, vc = ctx.get("tm_vac_targets"), ctx.get("tm_vac_carries")
    share = []
    if vt is not None and not pd.isna(vt) and vt >= 0.05:
        share.append(f"{vt:.0%} of team targets")
    if vc is not None and not pd.isna(vc) and vc >= 0.05:
        share.append(f"{vc:.0%} of carries")
    return (f"Injured teammates: {desc}" + (f" (normally {' and '.join(share)})" if share else "")
            + "; their role may grow while they're out.")


def find_targets(my, evaluator, ros, holes, candidates, table, context=None, owners=None,
                 upcoming_opponent=None, per_slot=8, status=None):
    """Trade targets at your weakest slots, ranked by marginal ROS value to YOUR lineup
    (lineup value with the player added minus without, re-optimized every week)."""
    context = context or {}
    owners = owners or {}
    base_ids = list(my.player_ids)
    base = evaluator.value(base_ids)
    n_weeks = evaluator.starters(base_ids)["week"].nunique() or 1
    hole_slots = holes[holes["gap"] > 0]
    positions = set().union(*[eligible_positions(s) for s in hole_slots["slot"]]) if len(hole_slots) else set()
    pool = ros[ros["position"].isin(positions) & ros["player_id"].isin(set(candidates))
               & ~ros["player_id"].isin(set(base_ids))]
    pool = pool.sort_values("ros", ascending=False).groupby("position").head(per_slot)
    rows = []
    for _, r in pool.iterrows():
        pid = r["player_id"]
        gain = evaluator.value(base_ids + [pid]) - base
        if gain <= 0:
            continue
        ctx = context.get(pid, {})
        ease, sched = schedule_next(table, pid)
        owner = owners.get(pid)
        hint = streak_hint(ctx)
        rows.append({
            "player_id": pid, "player_display_name": r["player_display_name"],
            "position": r["position"], "team": r["team"], "ros": r["ros"],
            "pos_rank": r.get("pos_rank"), "premium": r.get("premium", 0.0),
            "price": r.get("price", r["ros"]),
            "marginal": gain, "marginal_per_week": gain / n_weeks,
            "status": (status or {}).get(pid, "") or "Healthy",
            "next4_ease": ease, "next4": sched, "role": role_note(ctx),
            "hint": hint[0] if hint else "", "hint_text": hint[1] if hint else "",
            "owner": owner, "owner_is_opponent": bool(owner and owner == upcoming_opponent)})
    return pd.DataFrame(rows).sort_values("marginal", ascending=False).reset_index(drop=True) \
        if rows else pd.DataFrame()


def slot_averages(rosters, evaluator):
    """League average points per week at each lineup slot (e.g. RB2) across rosters."""
    per_team = [evaluator.starters(list(r.player_ids)).groupby("slot_label")["points"].mean()
                for r in rosters]
    return pd.concat(per_team, axis=1).mean(axis=1).to_dict() if per_team else {}


def team_profile(roster, evaluator, ros, league_avgs=None, n_needs=2):
    """What a known team needs and where it's deep.

    needs: positions of its starting slots furthest below the league average for that slot
      (or simply its weakest slots when there's nothing to compare with). Flex slots are
      skipped because they don't point to one position.
    strengths: positions where it has depth: bench players with real value (surplus).
    """
    st = evaluator.starters(list(roster.player_ids))
    by_slot = st.groupby("slot_label", sort=False).agg(slot=("slot", "first"),
                                                       current=("points", "mean"))
    by_slot = by_slot[[len(eligible_positions(s)) == 1 for s in by_slot["slot"]]]
    if league_avgs:
        by_slot["vs_league"] = by_slot["current"] - by_slot.index.map(
            lambda lab: league_avgs.get(lab, np.nan))
        weak = by_slot[by_slot["vs_league"] < 0].sort_values("vs_league").head(n_needs)
    else:
        weak = by_slot.sort_values("current").head(n_needs)
    needs = {s: float(v) for s, v in zip(weak["slot"], weak.get("vs_league", weak["current"]))}
    sur = surplus_players(roster, evaluator, ros)
    deep = sur[sur["is_surplus"]] if len(sur) else sur
    strengths = {}
    for pos, g in (deep.groupby("position") if len(deep) else []):
        strengths[pos] = g["player_display_name"].tolist()
    return {"needs": needs, "strengths": strengths}


def team_needs(roster, evaluator, ros):
    """Backward-compatible summary: {"needs": positions, "surplus": player ids}."""
    prof = team_profile(roster, evaluator, ros)
    sur = surplus_players(roster, evaluator, ros)
    return {"needs": set(prof["needs"]),
            "surplus": sur[sur["is_surplus"]]["player_id"].tolist() if len(sur) else []}


def offer_candidates(players, n_surplus=3, n_other=3):
    """Your players worth offering: your top bench surplus (by trade price) plus the other
    players with the highest trade appeal = trade price (what other managers would pay,
    premium included) minus what YOUR lineup would lose without them, e.g. a starter
    you're deep behind."""
    if players is None or players.empty:
        return players
    df = players.copy()
    df["price"] = df["price"] if "price" in df else df["ros"]
    df["appeal"] = df["price"] - df["marginal"]
    df = df[df["price"] > 0]
    surplus = df[df["is_surplus"]].sort_values("price", ascending=False).head(n_surplus)
    other = df[~df["is_surplus"]].sort_values("appeal", ascending=False).head(n_other)
    return pd.concat([surplus, other])


def propose_packages(my, targets, my_players, evaluator, draws, table, rosters=None,
                     max_targets=6, status=None, per_target=2, premiums=None):
    """1-for-1 and 2-for-1 offers for each top target, built from any of your players.

    my_players: surplus_players() output for YOUR roster (every player with ROS value,
    price and what your lineup loses without them). The players offered are those with
    the highest trade appeal (offer_candidates), so starters can be included.

    Each package is scored by the change in YOUR re-optimized lineup and, when the target's
    owner's roster is known, theirs. Ranking, in order:
      1. both lineups improve (known rosters; unknown = None ranks in the middle),
      2. a fair market price: at least the target's trade price (positional premium
         included) but no more than OVERPAY_TOLERANCE above it,
      3. fit with the other team: players you send fill their needs (slots below the
         league average) and the target comes from a position they're deep at,
      4. the most balanced, then your gain.
    Packages must add at least MIN_PACKAGE_GAIN points per week to your lineup. At most
    per_target packages per target."""
    rosters = rosters or {}
    if premiums is None:
        premiums = {**premium_map(targets), **premium_map(my_players)} if targets is not None else {}
    price = {**dict(zip(my_players["player_id"], my_players.get("price", my_players["ros"]))),
             **(dict(zip(targets["player_id"], targets.get("price", targets["ros"])))
                if targets is not None and len(targets) else {})}
    n_weeks = int(table["week"].nunique()) or 1
    offer = offer_candidates(my_players)
    offer_ids = offer["player_id"].tolist() if offer is not None and len(offer) else []
    if targets is None or targets.empty or not offer_ids:
        return pd.DataFrame()
    names = table.drop_duplicates("player_id").set_index("player_id")["player_display_name"]
    pos = table.drop_duplicates("player_id").set_index("player_id")["position"]
    surplus_ids = set(my_players.loc[my_players["is_surplus"], "player_id"])
    league_avgs = slot_averages(list(rosters.values()) + [my], evaluator) if len(rosters) > 1 else None
    profiles = {name: team_profile(r, evaluator, ros_values(table, None, r.player_ids),
                                   league_avgs)
                for name, r in rosters.items() if r is not None}
    gives = [(p,) for p in offer_ids] + list(combinations(offer_ids, 2))
    rows = []
    for _, t in targets.head(max_targets).iterrows():
        owner = t.get("owner") if isinstance(t.get("owner"), str) else None
        partner = rosters.get(owner) if owner else None
        prof = profiles.get(owner)
        for give in gives:
            if t["player_id"] in give:
                continue
            res = analyze_trade(my, list(give), [t["player_id"]], table, evaluator.slots, draws,
                                partner=partner, status=status, evaluator=evaluator,
                                premiums=premiums)
            me, them = res["me"], res["them"]
            if me["per_week"] < MIN_PACKAGE_GAIN:
                continue
            fits, why = [], []
            if prof:
                fits = [f"{names.get(p, p)} ({pos.get(p)})" for p in give
                        if pos.get(p) in prof["needs"]]
                if fits:
                    why.append("fills their need at " + ", ".join(sorted({pos.get(p) for p in give
                                                                          if pos.get(p) in prof["needs"]})))
                if t["position"] in prof["strengths"]:
                    why.append(f"they're deep at {t['position']}")
            target_price = price.get(t["player_id"], 0.0) / n_weeks
            balance = sum(price.get(p, 0.0) for p in give) / n_weeks - target_price
            fair = 0 <= balance <= OVERPAY_TOLERANCE * target_price
            if fair:
                why.append("fair market price")
            elif balance > 0:
                why.append(f"you overpay by {balance:.1f}/wk")
            else:
                why.append(f"below market price by {-balance:.1f}/wk")
            starters_sent = [names.get(p, p) for p in give if p not in surplus_ids]
            rows.append({
                "get": t["player_display_name"], "get_id": t["player_id"],
                "give": " + ".join(names.get(p, p) for p in give), "give_ids": list(give),
                "type": f"{len(give)}-for-1", "owner": owner,
                "owner_is_opponent": bool(t.get("owner_is_opponent")),
                "your_change_per_week": me["per_week"],
                "your_range": (me["per_week_low"], me["per_week_high"]),
                "their_change_per_week": them["per_week"],
                "their_estimate": "approximate" if them.get("approximate") else "lineup",
                # only known when the owner's roster is known (their lineup re-optimized)
                "both_improve": (None if them.get("approximate")
                                 else bool(me["change"] > 0 and them["change"] > 0)),
                # market price you pay minus what you get back (positive = you pay enough)
                "market_balance_per_week": balance, "fair_price": fair,
                "premium_per_week": premiums.get(t["player_id"], 0.0) / n_weeks,
                "fit": len(fits) + int(bool(prof) and t["position"] in prof["strengths"]),
                "their_needs": ", ".join(prof["needs"]) if prof else "",
                "sends_starter": ", ".join(starters_sent),
                "why": "; ".join(why),
                "verdict": res["verdict"]["label"]})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["_both"] = df["both_improve"].map({True: 2, None: 1, False: 0})
    df["_fair"] = df["fair_price"].astype(int)
    df["_balance"] = -(df["your_change_per_week"] - df["their_change_per_week"]).abs()
    df = df.sort_values(["_both", "_fair", "fit", "_balance", "your_change_per_week"],
                        ascending=[False, False, False, False, False])
    df = df.groupby("get_id", sort=False).head(per_target)
    return df.drop(columns=["_both", "_fair", "_balance"]).reset_index(drop=True)
