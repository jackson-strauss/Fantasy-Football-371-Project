"""Recommend which players to start and bench for a fantasy roster.

Usage (from the project root):
    python src/lineup.py --roster my_roster.txt
    python src/lineup.py --players "Josh Allen, Bijan Robinson, Puka Nacua, ..."
    python src/lineup.py --roster my_roster.txt --season 2026 --week 10

A roster file has one player name per line (blank lines and lines starting
with # are ignored).
"""
import argparse
import difflib
import re

import pandas as pd


# Standard lineup. FLEX can be filled by any of the listed positions.
DEFAULT_SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "K", "DST"]
FLEX_POSITIONS = {"RB", "WR", "TE"}

# Multi-position slots used by real leagues -> positions that may fill them.
# Listed from most to least restrictive; they're filled in this order.
FLEX_SLOTS = {
    "REC_FLEX": {"WR", "TE"},
    "WRRB_FLEX": {"RB", "WR"},
    "FLEX": FLEX_POSITIONS,
    "SUPER_FLEX": {"QB", "RB", "WR", "TE"},
}
SLOT_LABELS = {"REC_FLEX": "WR/TE", "WRRB_FLEX": "RB/WR", "FLEX": "FLEX",
               "SUPER_FLEX": "SUPERFLEX"}


def eligible_positions(slot):
    """Positions allowed in a lineup slot."""
    return FLEX_SLOTS.get(slot, {slot})


def normalize(name):
    """Lowercase, drop suffixes, spaces and punctuation.

    'Kenneth Walker III' -> 'kennethwalker', "Ja'Marr Chase" / 'Ja Marr Chase' -> 'jamarrchase'.
    """
    name = re.sub(r"[^a-z ]", "", name.lower().replace("-", " "))
    name = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", name)
    return name.replace(" ", "")


def match_roster(projections, roster_names):
    """Match user-entered names to projection rows.

    Returns (matched DataFrame, list of (name, suggestions) that didn't match).
    """
    proj = projections.copy()
    proj["_key"] = proj["player_display_name"].map(normalize)
    keys = proj["_key"].unique().tolist()

    rows, unmatched = [], []
    for name in roster_names:
        key = normalize(name)
        hits = proj[proj["_key"] == key]
        if hits.empty:
            close = difflib.get_close_matches(key, keys, n=3, cutoff=0.75)
            suggestions = proj[proj["_key"].isin(close)]["player_display_name"].unique().tolist()
            unmatched.append((name, suggestions))
            continue
        # If two players share a name, take the one with the larger projection
        rows.append(hits.sort_values("projected", ascending=False).iloc[0])

    matched = pd.DataFrame(rows).drop(columns="_key") if rows else proj.iloc[0:0].drop(columns="_key")
    return matched.drop_duplicates("player_id"), unmatched


def recommend_lineup(roster, slots=DEFAULT_SLOTS, score="projected"):
    """Fill lineup slots with the eligible players who have the highest `score`.

    `score` is a column name: "projected" (default), "floor" for a safe lineup,
    "ceiling" for a high-upside one, or any custom column.

    Single-position slots are filled first, then multi-position slots from most
    to least restrictive (WR/TE, RB/WR, FLEX, SUPERFLEX), each taking the best
    remaining eligible player. This greedy order is optimal for standard lineups.
    Players marked unavailable (Out, Doubtful, IR, ...) are never started.
    Returns (starters DataFrame with a 'slot' column, bench DataFrame).
    """
    pool = roster.sort_values(score, ascending=False)
    eligible = pool[pool["available"]] if "available" in pool.columns else pool
    used = set()
    starters = []

    flex_order = list(FLEX_SLOTS)
    ordered = ([s for s in slots if s not in FLEX_SLOTS]
               + sorted((s for s in slots if s in FLEX_SLOTS), key=flex_order.index))

    for slot in ordered:
        options = eligible[eligible["position"].isin(eligible_positions(slot))
                           & (~eligible["player_id"].isin(used))]
        if options.empty:
            starters.append({"slot": slot, "player_display_name": "(empty)"})
            continue
        pick = options.iloc[0]
        used.add(pick["player_id"])
        starters.append({"slot": slot, **pick.to_dict()})

    starters = pd.DataFrame(starters)
    bench = pool[~pool["player_id"].isin(used)]
    return starters, bench


def read_roster(args):
    if args.players:
        return [n.strip() for n in args.players.split(",") if n.strip()]
    with open(args.roster) as f:
        return [line.strip() for line in f
                if line.strip() and not line.strip().startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--roster", help="text file with one player name per line")
    src.add_argument("--players", help="comma-separated player names")
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    args = parser.parse_args()

    roster_names = read_roster(args)
    from predict_week import predict_week   # heavy; only needed for the CLI
    projections, season, week = predict_week(args.season, args.week)
    roster, unmatched = match_roster(projections, roster_names)
    starters, bench = recommend_lineup(roster)

    has_actual = "actual" in roster.columns and roster["actual"].notna().any()
    cols = ["slot", "player_display_name", "position", "team", "opponent_team",
            "projected", "injury_status"]
    if has_actual:
        cols.append("actual")

    print(f"\nRecommended lineup - {season} week {week}")
    print(starters.reindex(columns=cols).astype(object).fillna("").to_string(index=False))
    print(f"\nProjected total: {starters['projected'].sum():.1f}")
    if has_actual:
        print(f"Actual total:    {starters['actual'].sum():.1f}")

    print("\nBench")
    if bench.empty:
        print("  (none)")
    else:
        print(bench.reindex(columns=cols[1:]).astype(object).fillna("").to_string(index=False))

    if unmatched:
        print("\nNo projection for these players (on bye, inactive/injured, or name not recognized):")
        for name, suggestions in unmatched:
            hint = f"  did you mean: {', '.join(suggestions)}?" if suggestions else ""
            print(f"  - {name}{hint}")


if __name__ == "__main__":
    main()
