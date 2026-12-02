"""Altair charts for the app. Every chart has a title, labeled axes with units,
explicit domains and tooltips; colors come from display.py (validated palette, with
separate light and dark steps)."""
import altair as alt
import numpy as np
import pandas as pd

from display import (BASELINE_SHADE, DIVERGING, INK, MODEL_SHADE, MUTED, RISK_COLORS, RISK_ORDER,
                     SERIES_1, SURFACE, matchup_long, opp_label, player_label)
from lineup import SLOT_LABELS

ROW_STEP = 30            # px per player row in the range chart
SLOT_ORDER = ["QB", "RB", "WR", "TE", "REC_FLEX", "WRRB_FLEX", "FLEX", "SUPER_FLEX", "K", "DST"]


def _domain(lo, hi, pad=1.0):
    """Clean axis bounds: start at 0 unless something is negative, round out to 5s."""
    lo = min(0.0, float(np.nanmin(lo))) if np.size(lo) else 0.0
    hi = float(np.nanmax(hi)) if np.size(hi) else 10.0
    return [np.floor((lo - pad) / 5) * 5 if lo < 0 else 0.0, np.ceil((hi + pad) / 5) * 5]


def _lower_first(text):
    """"Fantasy points (PPR)" -> "fantasy points (PPR)" for use mid-sentence."""
    return text[:1].lower() + text[1:]


def _unique(labels):
    seen, out = {}, []
    for lab in labels:
        seen[lab] = seen.get(lab, 0) + 1
        out.append(lab if seen[lab] == 1 else f"{lab} ({seen[lab]})")
    return out


# ---------------------------------------------------------------------------
# Lineup range chart
# ---------------------------------------------------------------------------
def range_rows(starters, bench, missing=None):
    """Tidy rows for the range chart: starters ordered by slot (then projection), then
    the bench by projection. Empty slots and players without a game get a row with
    a note instead of a bar."""
    def row(r, group, slot=None):
        has_player = pd.notna(r.get("player_id")) and r.get("player_display_name") != "(empty)"
        projected = r.get("projected") if has_player else np.nan
        if has_player:
            label = player_label(r["player_display_name"], r["position"], r["team"])
        else:
            label = f"{SLOT_LABELS.get(slot, slot)} · empty slot"
        note = ("" if pd.notna(projected) else
                "No eligible healthy player" if not has_player else "No game this week")
        status = r.get("injury_status") if has_player else None
        status = status if isinstance(status, str) and status else ""
        available = bool(r.get("available", True)) if has_player else True
        slot_name = SLOT_LABELS.get(slot, slot) if slot else "Bench"
        return {"group": group, "slot": slot_name,
                "slot_order": SLOT_ORDER.index(slot) if slot in SLOT_ORDER else 99,
                "status": status or "Healthy",
                # small text at the end of the bar: the slot for starters, injury status
                # for bench players who can't start
                "tag": slot_name if slot else ("" if available else status),
                "available": available,
                "label": label, "projected": projected,
                "floor": r.get("floor") if has_player else np.nan,
                "median": r.get("median", projected) if has_player else np.nan,
                "ceiling": r.get("ceiling") if has_player else np.nan,
                "risk": r.get("risk") if has_player else None,
                "matchup": (matchup_long(r.get("team"), r.get("opponent_team"), r.get("is_home"))
                            if has_player else ""),
                "note": note}

    rows = [row(r, "Starters", r["slot"]) for _, r in starters.iterrows()]
    rows += [row(r, "Bench") for _, r in bench.iterrows()]
    if missing is not None:
        for pid, r in missing.iterrows():
            rows.append(row({**r.to_dict(), "player_id": pid, "projected": np.nan}, "Bench"))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["_p"] = df["projected"].fillna(-1e9)
    df = pd.concat([
        df[df["group"] == "Starters"].sort_values(["slot_order", "_p"], ascending=[True, False]),
        df[df["group"] == "Bench"].sort_values("_p", ascending=False),
    ]).drop(columns="_p")
    df["label"] = _unique(df["label"].tolist())
    return df.reset_index(drop=True)


def range_chart(df, title, unit, theme, x_domain, show_legend=True):
    """Horizontal floor-to-ceiling bars, a tick at the projection and a ring at the
    median, colored by risk label."""
    ink, surface, muted = INK[theme], SURFACE[theme], MUTED[theme]
    order = df["label"].tolist()
    tooltip = [
        alt.Tooltip("label:N", title="Player"),
        alt.Tooltip("slot:N", title="Slot"),
        alt.Tooltip("matchup:N", title="Matchup"),
        alt.Tooltip("floor:Q", title="Floor (10th percentile)", format=".1f"),
        alt.Tooltip("median:Q", title="Median", format=".1f"),
        alt.Tooltip("projected:Q", title="Projection", format=".1f"),
        alt.Tooltip("ceiling:Q", title="Ceiling (90th percentile)", format=".1f"),
        alt.Tooltip("risk:N", title="Risk"),
        alt.Tooltip("status:N", title="Injury status"),
    ]
    y = alt.Y("label:N", sort=order, title="Player · position · team",
              axis=alt.Axis(labelLimit=170, ticks=False, domain=False, labelPadding=6))
    x_scale = alt.Scale(domain=x_domain, nice=False, zero=False)
    base = alt.Chart(df).encode(y=y)
    has = base.transform_filter("isValid(datum.projected)")

    bars = has.mark_bar(height=12, cornerRadius=4).encode(
        x=alt.X("floor:Q", title=unit, scale=x_scale,
                axis=alt.Axis(tickMinStep=5, grid=True, format="d")),
        x2="ceiling:Q",
        color=alt.Color("risk:N", scale=alt.Scale(domain=RISK_ORDER, range=RISK_COLORS[theme]),
                        legend=alt.Legend(title="Risk", orient="top", direction="horizontal")
                        if show_legend else None),
        # players who can't start this week (IR, Out...) are faded
        opacity=alt.condition("datum.available", alt.value(1.0), alt.value(0.35)),
        tooltip=tooltip)
    tick = has.mark_tick(thickness=3, size=22, color=ink).encode(x="projected:Q", tooltip=tooltip)
    median = has.mark_point(shape="circle", filled=True, size=55, color=surface,
                            stroke=ink, strokeWidth=2).encode(x="median:Q", tooltip=tooltip)
    tag = has.transform_filter("datum.tag != ''").mark_text(
        align="left", dx=6, color=muted, fontSize=11).encode(x="ceiling:Q", text="tag:N")
    note = base.transform_filter("!isValid(datum.projected)").mark_text(
        align="left", dx=6, color=muted, fontStyle="italic").encode(
        x=alt.datum(x_domain[0], scale=x_scale), text="note:N")
    return (alt.layer(bars, tick, median, tag, note)
            .properties(title=alt.Title(title, anchor="start"), height=alt.Step(ROW_STEP),
                        width="container"))


# ---------------------------------------------------------------------------
# Margin of victory (win-probability simulation)
# ---------------------------------------------------------------------------
def margin_chart(margin, unit, theme, bin_width=5):
    lo = np.floor(margin.min() / bin_width) * bin_width
    hi = np.ceil(margin.max() / bin_width) * bin_width + bin_width
    counts, edges = np.histogram(margin, bins=np.arange(lo, hi + bin_width, bin_width))
    df = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "share": counts / counts.sum()})
    df = df[df["share"] > 0]
    df["outcome"] = np.where(df["start"] >= 0, "Win", "Loss")
    bars = alt.Chart(df).mark_bar(color=SERIES_1[theme], cornerRadiusTopLeft=4,
                                  cornerRadiusTopRight=4,
                                  stroke=SURFACE[theme], strokeWidth=2).encode(   # 2px gap
        x=alt.X("start:Q", title=f"Your margin over your opponent, {_lower_first(unit)}",
                scale=alt.Scale(domain=[float(df['start'].min()), float(df['end'].max())], nice=False),
                axis=alt.Axis(format="d", tickMinStep=bin_width)),
        x2="end:Q",
        y=alt.Y("share:Q", title="Share of simulated weeks", axis=alt.Axis(format="%"),
                scale=alt.Scale(domainMin=0)),
        y2=alt.datum(0),                                   # columns rise from the baseline
        tooltip=[alt.Tooltip("start:Q", title="Margin from", format="+d"),
                 alt.Tooltip("end:Q", title="to", format="+d"),
                 alt.Tooltip("share:Q", title="Share of weeks", format=".1%"),
                 alt.Tooltip("outcome:N", title="Result")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK[theme], strokeWidth=2).encode(x="x:Q")
    label = alt.Chart(pd.DataFrame({"x": [0], "t": ["← loss | win →"]})).mark_text(
        dy=-6, baseline="bottom", color=MUTED[theme]).encode(x="x:Q", y=alt.value(0), text="t:N")
    return (alt.layer(bars, zero, label)
            .properties(title=alt.Title("Simulated margin of victory (10,000 weeks)",
                                        anchor="start"), height=220, width="container"))


# ---------------------------------------------------------------------------
# Outlook: projections by week with a floor-to-ceiling band
# ---------------------------------------------------------------------------
def outlook_chart(df, title, unit, theme, y_domain, weeks, subtitle=None):
    """One player's weeks, labeled for reading at a glance: the player as the title, each
    week's opponent under the week number, the projection printed on each point, a shaded
    floor-to-ceiling band, and a BYE marker. Lines break across byes."""
    d = df.sort_values("week").copy()
    d["segment"] = d["is_bye"].astype(int).cumsum()          # a bye starts a new segment
    d["opp"] = [opp_label(o, h) for o, h in zip(d["opponent_team"], d["is_home"])]
    # two-line axis label: "Wk 14" over "@ ATL" (or "BYE")
    d["xlabel"] = [f"Wk {int(w)}|{o}" for w, o in zip(d["week"], d["opp"])]
    d["proj_text"] = [f"{v:.1f}" if pd.notna(v) else "" for v in d["projected"]]
    order = d["xlabel"].tolist()
    color = SERIES_1[theme]
    x = alt.X("xlabel:O", sort=order, title="NFL week and opponent",
              axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')",
                            labelLineHeight=14, labelPadding=6, ticks=False))
    y_scale = alt.Scale(domain=y_domain, nice=False)
    tooltip = [alt.Tooltip("week:Q", title="Week"), alt.Tooltip("opp:N", title="Opponent"),
               alt.Tooltip("matchup:N", title="Matchup difficulty"),
               alt.Tooltip("floor:Q", title="Floor (10th percentile)", format=".1f"),
               alt.Tooltip("projected:Q", title="Projection", format=".1f"),
               alt.Tooltip("ceiling:Q", title="Ceiling (90th percentile)", format=".1f")]
    base = alt.Chart(d)
    games = base.transform_filter("!datum.is_bye")
    band = games.mark_area(opacity=0.18, color=color).encode(
        x=x, y=alt.Y("floor:Q", title=unit, scale=y_scale,
                     axis=alt.Axis(format="d", tickCount=5)),
        y2="ceiling:Q", detail="segment:N", tooltip=tooltip)
    line = games.mark_line(color=color, strokeWidth=2.5).encode(
        x=x, y="projected:Q", detail="segment:N")
    pts = games.mark_point(filled=True, size=90, color=color, stroke=SURFACE[theme],
                           strokeWidth=2, opacity=1).encode(x=x, y="projected:Q", tooltip=tooltip)
    values = games.mark_text(dy=-13, fontSize=12, fontWeight="bold", color=INK[theme]).encode(
        x=x, y="projected:Q", text="proj_text:N")
    layers = [band, line, pts, values]
    if d["actual"].notna().any():
        layers.append(games.transform_filter("isValid(datum.actual)")
                      .mark_point(shape="diamond", filled=True, size=70, color=INK[theme])
                      .encode(x=x, y="actual:Q",
                              tooltip=[alt.Tooltip("week:Q", title="Week"),
                                       alt.Tooltip("actual:Q", title="Actual", format=".1f")]))
    if d["is_bye"].any():
        mid = y_domain[0] + 0.5 * (y_domain[1] - y_domain[0])
        byes = base.transform_filter("datum.is_bye").transform_calculate(y=str(mid), t="'BYE'")
        layers.append(byes.mark_rule(color=MUTED[theme], strokeDash=[3, 3]).encode(x=x))
        layers.append(byes.mark_text(fontWeight="bold", fontSize=12, color=MUTED[theme], dx=0,
                                     dy=-8).encode(x=x, y=alt.Y("y:Q", scale=y_scale), text="t:N"))
    return (alt.layer(*layers)
            .properties(title=alt.Title(title, subtitle=subtitle or "", anchor="start",
                                        fontSize=15, subtitleFontSize=12,
                                        subtitleColor=MUTED[theme], offset=8),
                        height=240, width="container",
                        # room above the title: Streamlit's chart frame clips the top edge
                        padding={"top": 14, "left": 5, "right": 5, "bottom": 5}))


# ---------------------------------------------------------------------------
# "Why this projection": factor contributions as a diverging bar chart
# ---------------------------------------------------------------------------
def contribution_chart(factors, pos_label, theme, title, label_min=0.3):
    """factors: [(group, contribution, sentence), ...]. Bars start at zero and go right
    (raises the projection) or left (lowers it), relative to a typical player."""
    df = pd.DataFrame(factors, columns=["factor", "points", "sentence"])
    df["direction"] = np.where(df["points"] >= 0, "Raises", "Lowers")
    df["label"] = [f"{v:+.1f}" if abs(v) >= label_min else "" for v in df["points"]]
    m = max(1.0, float(np.ceil(df["points"].abs().max() + 0.5)))
    x = alt.X("points:Q", title=f"Points above (+) or below (−) a typical {pos_label} (fantasy points)",
              scale=alt.Scale(domain=[-m, m], nice=False),
              axis=alt.Axis(tickCount=6, tickMinStep=1,
                            labelExpr="datum.value > 0 ? '+' + format(datum.value, 'd') "
                                      ": format(datum.value, 'd')"))
    y = alt.Y("factor:N", sort=alt.EncodingSortField("points", order="descending"), title="Factor",
              axis=alt.Axis(labelLimit=150, ticks=False, domain=False))
    colors = DIVERGING[theme]
    bars = alt.Chart(df).mark_bar(height=14, cornerRadius=3).encode(
        x=x, x2=alt.datum(0), y=y,
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises", "Lowers"],
                                                       range=[colors["Raises"], colors["Lowers"]]),
                        legend=alt.Legend(title="Effect on projection", orient="top",
                                          direction="horizontal")),
        tooltip=[alt.Tooltip("factor:N", title="Factor"),
                 alt.Tooltip("points:Q", title="Effect (points)", format="+.2f"),
                 alt.Tooltip("sentence:N", title="Details")])
    # value labels just past the end of each bar (right for positive, left for negative)
    pos_labels = alt.Chart(df[df["points"] >= 0]).mark_text(
        align="left", dx=4, fontSize=11, color=MUTED[theme]).encode(x=x, y=y, text="label:N")
    neg_labels = alt.Chart(df[df["points"] < 0]).mark_text(
        align="right", dx=-4, fontSize=11, color=MUTED[theme]).encode(x=x, y=y, text="label:N")
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=INK[theme], strokeWidth=1.5).encode(
        x=alt.X("z:Q", scale=alt.Scale(domain=[-m, m], nice=False)))
    return (alt.layer(bars, pos_labels, neg_labels, zero)
            .properties(title=alt.Title(title, anchor="start", fontSize=13),
                        height=alt.Step(24), width="container"))


# ---------------------------------------------------------------------------
# How it works: factor impact, accuracy
# ---------------------------------------------------------------------------
def factor_impact_chart(impacts, title, theme, x_max):
    """Average |contribution| of each factor for one position group, largest first."""
    df = pd.DataFrame(sorted(impacts.items(), key=lambda kv: -kv[1]),
                      columns=["factor", "points"])
    return (alt.Chart(df).mark_bar(height=12, cornerRadiusEnd=4, color=SERIES_1[theme]).encode(
        x=alt.X("points:Q", title="Average effect on projection (fantasy points)",
                scale=alt.Scale(domain=[0, x_max], nice=False),
                axis=alt.Axis(format=".1f", tickCount=4)),
        y=alt.Y("factor:N", sort="-x", title="Factor",
                axis=alt.Axis(labelLimit=140, ticks=False, domain=False)),
        tooltip=[alt.Tooltip("factor:N", title="Factor"),
                 alt.Tooltip("points:Q", title="Average effect (points)", format=".2f")])
        .properties(title=alt.Title(title, anchor="start", fontSize=13),
                    height=alt.Step(20), width="container"))


def error_chart(error_by_pos, order, labels, unit, theme):
    """Dumbbell: average error of the last-3-games baseline vs the model, per position."""
    rows = []
    for p in order:
        e = error_by_pos.get(p)
        if e:
            rows += [{"group": labels[p], "method": "Last-3-games average", "mae": e["baseline_mae"], "n": e["n"]},
                     {"group": labels[p], "method": "Model", "mae": e["model_mae"], "n": e["n"]}]
    df = pd.DataFrame(rows)
    hi = float(np.ceil(df["mae"].max() + 0.5))
    x = alt.X("mae:Q", title=f"Average error per player per game, {_lower_first(unit)}; lower is better",
              scale=alt.Scale(domain=[0, hi], nice=False), axis=alt.Axis(format=".0f"))
    y = alt.Y("group:N", sort=[labels[p] for p in order], title="Position",
              axis=alt.Axis(labelLimit=150, ticks=False, domain=False))
    line = alt.Chart(df).mark_line(color=MUTED[theme], strokeWidth=2).encode(x=x, y=y, detail="group:N")
    dots = alt.Chart(df).mark_point(size=110, strokeWidth=2.5, opacity=1).encode(
        x=x, y=y,
        color=alt.Color("method:N", scale=alt.Scale(
            domain=["Last-3-games average", "Model"],
            range=[BASELINE_SHADE[theme], MODEL_SHADE[theme]]),
            legend=alt.Legend(title=None, orient="bottom", direction="horizontal")),
        shape=alt.Shape("method:N", scale=alt.Scale(domain=["Last-3-games average", "Model"],
                                                    range=["circle", "circle"]), legend=None),
        fill=alt.Fill("method:N", scale=alt.Scale(domain=["Last-3-games average", "Model"],
                                                  range=[SURFACE[theme], MODEL_SHADE[theme]]),
                      legend=None),
        tooltip=[alt.Tooltip("group:N", title="Position"), alt.Tooltip("method:N", title="Method"),
                 alt.Tooltip("mae:Q", title="Average error (points)", format=".2f"),
                 alt.Tooltip("n:Q", title="Player-games", format=",")])
    return (alt.layer(line, dots)
            .properties(title=alt.Title("Average error: model vs. last-3-games average",
                                        anchor="start", fontSize=13),
                        height=alt.Step(30), width="container"))


def hit_rate_chart(range_by_pos, order, labels, theme, target=0.8):
    """Share of games inside the floor-to-ceiling range per position, with the 80% target."""
    df = pd.DataFrame([{"group": labels[p], "inside": range_by_pos[p]["inside"],
                        "below": range_by_pos[p]["below_floor"],
                        "above": range_by_pos[p]["above_ceiling"], "n": range_by_pos[p]["n"]}
                       for p in order if p in range_by_pos])
    x = alt.X("inside:Q", title="Games where the real score landed between floor and ceiling",
              scale=alt.Scale(domain=[0, 1], nice=False), axis=alt.Axis(format="%", tickCount=5))
    y = alt.Y("group:N", sort=[labels[p] for p in order], title="Position",
              axis=alt.Axis(labelLimit=150, ticks=False, domain=False))
    bars = alt.Chart(df).mark_bar(height=14, cornerRadiusEnd=4, color=SERIES_1[theme]).encode(
        x=x, y=y,
        tooltip=[alt.Tooltip("group:N", title="Position"),
                 alt.Tooltip("inside:Q", title="Inside the range", format=".1%"),
                 alt.Tooltip("below:Q", title="Below the floor", format=".1%"),
                 alt.Tooltip("above:Q", title="Above the ceiling", format=".1%"),
                 alt.Tooltip("n:Q", title="Player-games", format=",")])
    values = alt.Chart(df).mark_text(align="right", dx=-6, color="#ffffff", fontSize=11).encode(
        x=x, y=y, text=alt.Text("inside:Q", format=".0%"))
    tgt = pd.DataFrame({"t": [target], "label": [f"Target {target:.0%}"]})
    rule = alt.Chart(tgt).mark_rule(color=INK[theme], strokeDash=[5, 3], strokeWidth=2).encode(
        x=alt.X("t:Q", scale=alt.Scale(domain=[0, 1], nice=False)))
    rule_label = alt.Chart(tgt).mark_text(align="left", dx=4, dy=-6, baseline="bottom",
                                          color=INK[theme], fontSize=11).encode(
        x=alt.X("t:Q", scale=alt.Scale(domain=[0, 1], nice=False)), y=alt.value(0), text="label:N")
    return (alt.layer(bars, values, rule, rule_label)
            .properties(title=alt.Title("Floor-to-ceiling hit rate by position", anchor="start",
                                        fontSize=13),
                        height=alt.Step(30), width="container"))


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------
def ros_chart(df, unit, theme, span):
    """Rest-of-season value per player: 10th-90th percentile bar with a tick at the
    accuracy-weighted ROS value. df: player label, ros, ros_floor, ros_ceiling, status."""
    order = df.sort_values("ros", ascending=False)["label"].tolist()
    hi = float(np.ceil((df["ros_ceiling"].max() + 5) / 10) * 10)
    x = alt.X("ros_floor:Q", title=f"Rest-of-season value, {span}: {_lower_first(unit)}, accuracy-weighted",
              scale=alt.Scale(domain=[0, hi], nice=False), axis=alt.Axis(format="d"))
    y = alt.Y("label:N", sort=order, title="Player · position · team",
              axis=alt.Axis(labelLimit=170, ticks=False, domain=False))
    tooltip = [alt.Tooltip("label:N", title="Player"),
               alt.Tooltip("ros:Q", title="ROS value (estimate)", format=".1f"),
               alt.Tooltip("ros_floor:Q", title="Low end (10th pct)", format=".1f"),
               alt.Tooltip("ros_ceiling:Q", title="High end (90th pct)", format=".1f"),
               alt.Tooltip("games:Q", title="Games counted"),
               alt.Tooltip("status:N", title="Status")]
    bars = alt.Chart(df).mark_bar(height=12, cornerRadius=4, color=SERIES_1[theme]).encode(
        x=x, x2="ros_ceiling:Q", y=y,
        opacity=alt.condition("datum.games > 0", alt.value(1.0), alt.value(0.35)), tooltip=tooltip)
    tick = alt.Chart(df).mark_tick(thickness=3, size=22, color=INK[theme]).encode(
        x=alt.X("ros:Q", scale=alt.Scale(domain=[0, hi], nice=False)), y=y, tooltip=tooltip)
    return (alt.layer(bars, tick)
            .properties(title=alt.Title("Rest-of-season value (estimate with 80% range)",
                                        anchor="start", fontSize=13),
                        height=alt.Step(26), width="container"))


def trade_week_chart(weekly, unit, theme):
    """Change in your best lineup's projected points each week from a trade."""
    df = weekly.reset_index().rename(columns={"index": "week"})
    df["direction"] = np.where(df["change"] >= 0, "Raises", "Lowers")
    m = max(1.0, float(np.ceil(df["change"].abs().max() + 1)))
    colors = DIVERGING[theme]
    bars = alt.Chart(df).mark_bar(cornerRadius=3, size=26).encode(
        x=alt.X("week:O", title="NFL week", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("change:Q", title=f"Change in your lineup: {_lower_first(unit)} per week",
                scale=alt.Scale(domain=[-m, m], nice=False),
                axis=alt.Axis(labelExpr="datum.value > 0 ? '+' + format(datum.value, 'd') "
                                        ": format(datum.value, 'd')")),
        y2=alt.datum(0),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises", "Lowers"],
                                                       range=[colors["Raises"], colors["Lowers"]]),
                        legend=alt.Legend(title="Your lineup", orient="top", direction="horizontal")),
        tooltip=[alt.Tooltip("week:O", title="Week"),
                 alt.Tooltip("before:Q", title="Lineup before (projected)", format=".1f"),
                 alt.Tooltip("after:Q", title="Lineup after (projected)", format=".1f"),
                 alt.Tooltip("change:Q", title="Change", format="+.1f")])
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=INK[theme], strokeWidth=1.5).encode(y="z:Q")
    return (alt.layer(bars, zero)
            .properties(title=alt.Title("Week-by-week change (lineup re-optimized each week)",
                                        anchor="start", fontSize=13),
                        height=240, width="container"))
