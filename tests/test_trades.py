"""Unit tests for src/trades.py on toy data. Run from the project root:

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import trades  # noqa: E402
from trades import Roster  # noqa: E402

SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX"]
WEEKS = [13, 14, 15]

# player_id: (name, position, team, points per week, bye week, ease)
PLAYERS = {
    "qb": ("Quinn", "QB", "AAA", 20.0, None, 0.5),
    "r1": ("Rex", "RB", "AAA", 15.0, None, 0.5),
    "r2": ("Ray", "RB", "AAA", 6.0, None, 0.5),
    "w1": ("Walt", "WR", "AAA", 14.0, None, 0.5),
    "w2": ("Wes", "WR", "AAA", 12.0, None, 0.5),
    "w3": ("Will", "WR", "AAA", 11.0, None, 0.5),
    "w4": ("Wade", "WR", "AAA", 10.0, None, 0.5),
    "t1": ("Tess", "TE", "AAA", 8.0, None, 0.5),
    # other teams
    "p1": ("Pat", "RB", "BBB", 14.0, 14, 0.9),      # on bye in week 14, easy schedule
    "pw": ("Pip", "WR", "BBB", 7.0, None, 0.5),
    "pq": ("Paz", "QB", "BBB", 18.0, None, 0.5),
    "pt": ("Pia", "TE", "BBB", 9.0, None, 0.5),
    "x1": ("Xan", "RB", "CCC", 30.0, None, 0.2),    # star: beyond what the user can afford
    "x2": ("Xia", "TE", "CCC", 12.0, None, 0.1),
}


def weekly():
    rows = []
    for pid, (name, pos, team, pts, bye, ease) in PLAYERS.items():
        for h, w in enumerate(WEEKS, 1):
            on_bye = w == bye
            rows.append({"player_id": pid, "player_display_name": name, "position": pos,
                         "team": team, "week": w, "horizon": h, "is_bye": on_bye,
                         "projected": np.nan if on_bye else pts,
                         "median": np.nan if on_bye else pts,
                         "floor": np.nan if on_bye else pts * 0.5,
                         "ceiling": np.nan if on_bye else pts * 1.5,
                         "ease": np.nan if on_bye else ease})
    return pd.DataFrame(rows)


MY = Roster("Me", ("qb", "r1", "r2", "w1", "w2", "w3", "w4", "t1"))
PARTNER = Roster("Them", ("p1", "pw", "pq", "pt"))


class TestWeights(unittest.TestCase):
    def test_weights_from_measured_errors(self):
        rows = [{"horizon": 1, "mae": 5.0}, {"horizon": 2, "mae": 5.5}, {"horizon": 3, "mae": 5.2}]
        w = trades.ros_weights(rows, [1, 2, 3, 4, 5])
        self.assertEqual(w[1], 1.0)
        self.assertAlmostEqual(w[2], 5.0 / 5.5, places=3)
        # weeks further out never count more than nearer ones (running minimum)
        self.assertAlmostEqual(w[3], w[2], places=3)
        self.assertLessEqual(w[5], w[4])
        self.assertLessEqual(w[4], w[3])

    def test_no_measurements_means_equal_weights(self):
        self.assertEqual(trades.ros_weights([], [1, 2, 3]), {1: 1.0, 2: 1.0, 3: 1.0})


class TestAvailability(unittest.TestCase):
    def test_out_misses_first_week_ir_misses_all(self):
        out = trades.unavailable_weeks({"a": "Out", "b": "Injured reserve", "c": "Questionable",
                                        "d": ""}, WEEKS)
        self.assertEqual(out["a"][0], {13})
        self.assertEqual(out["b"][0], set(WEEKS))
        self.assertNotIn("c", out)
        self.assertNotIn("d", out)

    def test_ir_return_assumption(self):
        out = trades.unavailable_weeks({"b": "Injured reserve"}, WEEKS, ir_return_after=1)
        self.assertEqual(out["b"][0], {13})

    def test_value_table_zeroes_byes_and_outs(self):
        t = trades.value_table(weekly(), {"r1": "Out"}, {1: 1.0, 2: 0.9, 3: 0.8})
        p1_bye = t[(t.player_id == "p1") & (t.week == 14)].iloc[0]
        self.assertFalse(p1_bye["playing"])
        self.assertEqual(p1_bye["points"], 0.0)
        r1 = t[t.player_id == "r1"].set_index("week")
        self.assertEqual(r1.loc[13, "points"], 0.0)
        self.assertEqual(r1.loc[14, "points"], 15.0)
        self.assertAlmostEqual(r1.loc[15, "weighted"], 15.0 * 0.8)

    def test_end_week(self):
        t = trades.value_table(weekly(), end_week=14)
        self.assertEqual(sorted(t.week.unique()), [13, 14])


class TestRosValue(unittest.TestCase):
    def test_ros_sum_weighting_and_range(self):
        t = trades.value_table(weekly(), {}, {1: 1.0, 2: 0.5, 3: 0.5})
        draws = trades.OutcomeDraws(t, n_sims=2000)
        ros = trades.ros_values(t, draws).set_index("player_id")
        self.assertAlmostEqual(ros.loc["qb", "ros"], 20 + 10 + 10)
        self.assertAlmostEqual(ros.loc["qb", "ros_unweighted"], 60)
        self.assertEqual(ros.loc["p1", "games"], 2)
        self.assertEqual(ros.loc["p1", "bye_weeks"], [14])
        self.assertLess(ros.loc["qb", "ros_floor"], ros.loc["qb", "ros"])
        self.assertGreater(ros.loc["qb", "ros_ceiling"], ros.loc["qb", "ros"])


class TestTradeAnalyzer(unittest.TestCase):
    def setUp(self):
        self.t = trades.value_table(weekly(), {}, {1: 1.0, 2: 1.0, 3: 1.0})
        self.draws = trades.OutcomeDraws(self.t, n_sims=2000)

    def test_lineup_reoptimized_each_week_with_bye(self):
        # Send two bench WRs for an RB who is on bye in week 14.
        res = trades.analyze_trade(MY, ["w3", "w4"], ["p1"], self.t, SLOTS, self.draws,
                                   partner=PARTNER)
        weekly_change = res["me"]["weekly"]["change"]
        # Weeks 13/15: RB2 6 -> 14 (+8), FLEX 11 -> 6 (Ray moves to FLEX): +3
        self.assertAlmostEqual(weekly_change[13], 3.0)
        self.assertAlmostEqual(weekly_change[15], 3.0)
        # Week 14: Pat is on bye, Ray plays RB2, nobody is left for FLEX: 17 -> 6
        self.assertAlmostEqual(weekly_change[14], -11.0)
        slots = res["me"]["slots"]["change"]
        self.assertAlmostEqual(slots["RB2"], 16.0 / 3)
        self.assertAlmostEqual(slots["FLEX"], -21.0 / 3)          # 11 -> 6, 0, 6
        self.assertAlmostEqual(slots.sum(), res["me"]["per_week"])  # slots add up to the total
        self.assertAlmostEqual(res["me"]["per_week"], -5.0 / 3)
        self.assertTrue(any("FLEX in week 14" in w for w in res["warnings"]))
        self.assertFalse(res["them"]["approximate"])

    def test_only_new_holes_are_warned(self):
        # Nobody on the roster can play K, so that slot is empty before AND after the
        # trade: it must not be reported as a hole the trade creates.
        slots = SLOTS + ["K"]
        res = trades.analyze_trade(MY, ["w4"], ["pt"], self.t, slots, self.draws)
        self.assertFalse(any("leaves your lineup short" in w for w in res["warnings"]))

    def test_unknown_partner_is_approximate(self):
        res = trades.analyze_trade(MY, ["w4"], ["pt"], self.t, SLOTS, self.draws)
        self.assertTrue(res["them"]["approximate"])
        # their side: they receive Wade (30) and send Pia (27)
        self.assertAlmostEqual(res["them"]["change"], 30.0 - 27.0)

    def test_injury_warnings(self):
        t = trades.value_table(weekly(), {"pt": "Injured reserve"}, {})
        res = trades.analyze_trade(MY, ["w4"], ["pt"], t, SLOTS, trades.OutcomeDraws(t, 500),
                                   status={"pt": "Injured reserve"})
        self.assertTrue(any("injured reserve" in w for w in res["warnings"]))

    def test_verdict(self):
        self.assertEqual(trades.verdict(np.full(100, 5.0))["label"], "Favors you")
        self.assertEqual(trades.verdict(np.full(100, -5.0))["label"], "Favors them")
        self.assertEqual(trades.verdict(np.linspace(-5, 5, 101))["label"], "Roughly even")

    def test_verdict_window_is_40_to_60(self):
        def share(p):  # samples where you come out ahead in a share p of outcomes
            return np.where(np.arange(1000) < p * 1000, 1.0, -1.0)
        self.assertEqual(trades.verdict(share(0.65))["label"], "Favors you")
        self.assertEqual(trades.verdict(share(0.61))["label"], "Favors you")
        self.assertEqual(trades.verdict(share(0.55))["label"], "Roughly even")
        self.assertEqual(trades.verdict(share(0.45))["label"], "Roughly even")
        self.assertEqual(trades.verdict(share(0.39))["label"], "Favors them")

    def test_premium_charged_for_players_you_get(self):
        ros = trades.add_trade_prices(trades.ros_values(self.t))
        prem = trades.premium_map(ros)
        plain = trades.analyze_trade(MY, ["w3"], ["pw"], self.t, SLOTS, self.draws, partner=PARTNER)
        paid = trades.analyze_trade(MY, ["w3"], ["pw"], self.t, SLOTS, self.draws, partner=PARTNER,
                                    premiums={**prem, "pw": 50.0})
        self.assertAlmostEqual(paid["premium"]["net"], prem.get("w3", 0.0) - 50.0)
        self.assertLess(paid["verdict"]["p_you_ahead"], plain["verdict"]["p_you_ahead"] + 1e-9)
        self.assertLess(paid["verdict"]["net_mean"], plain["verdict"]["net_mean"])


class TestPremium(unittest.TestCase):
    def test_elite_factor_curve(self):
        self.assertEqual(trades.elite_factor(1), 1.0)
        self.assertAlmostEqual(trades.elite_factor(5), (20 / 24) ** 2)
        self.assertAlmostEqual(trades.elite_factor(12), (13 / 24) ** 2)
        self.assertEqual(trades.elite_factor(25), 0.0)
        self.assertGreater(trades.elite_factor(2), trades.elite_factor(3))

    def test_prices_by_position(self):
        ros = pd.DataFrame({"player_id": ["rb1", "rb2", "wr1", "te1", "qb1", "k1"],
                            "position": ["RB", "RB", "WR", "TE", "QB", "K"],
                            "ros": [100.0, 90.0, 100.0, 100.0, 100.0, 100.0]})
        p = trades.add_trade_prices(ros).set_index("player_id")
        self.assertAlmostEqual(p.loc["rb1", "price"], 150.0)            # #1 RB: +50%
        self.assertAlmostEqual(p.loc["wr1", "price"], 150.0)            # #1 WR: +50%
        self.assertAlmostEqual(p.loc["te1", "price"], 130.0)
        self.assertAlmostEqual(p.loc["qb1", "price"], 120.0)
        self.assertAlmostEqual(p.loc["k1", "price"], 105.0)
        # the #2 RB's premium is smaller than #1's, in share as well as in points
        self.assertLess(p.loc["rb2", "premium"] / 90.0, 0.5)
        self.assertEqual(p.loc["rb2", "pos_rank"], 2)

    def test_no_premium_outside_top_depth(self):
        ros = pd.DataFrame({"player_id": [f"r{i}" for i in range(30)], "position": ["RB"] * 30,
                            "ros": np.linspace(100, 10, 30)})
        p = trades.add_trade_prices(ros)
        self.assertTrue((p.loc[p["pos_rank"] > trades.PREMIUM_DEPTH, "premium"] == 0).all())

    def test_slot_labels(self):
        self.assertEqual(trades.slot_labels(["QB", "RB", "RB", "FLEX", "SUPER_FLEX"]),
                         ["QB", "RB1", "RB2", "FLEX", "SUPERFLEX"])


class TestFinder(unittest.TestCase):
    def setUp(self):
        self.t = trades.value_table(weekly(), {}, {1: 1.0, 2: 1.0, 3: 1.0})
        self.ev = trades.LineupEvaluator(self.t, SLOTS)
        self.ros = trades.ros_values(self.t)
        self.candidates = [p for p in PLAYERS if p not in MY.player_ids]

    def test_surplus_is_bench_with_value(self):
        sur = trades.surplus_players(MY, self.ev, self.ros).set_index("player_id")
        self.assertTrue(sur.loc["w4", "is_surplus"])       # never starts
        self.assertFalse(sur.loc["qb", "is_surplus"])
        self.assertAlmostEqual(sur.loc["w4", "marginal"], 0.0)

    def test_premium_puts_elite_players_out_of_reach(self):
        # With prices, the realistic pool shrinks or stays the same, never grows
        priced = trades.add_trade_prices(self.ros)
        sur = trades.surplus_players(MY, self.ev, priced)
        cap = trades.trade_capacity(sur, 3)
        holes_priced = trades.roster_holes(MY, self.ev, priced, self.candidates, cap)
        sur0 = trades.surplus_players(MY, self.ev, self.ros)
        holes_plain = trades.roster_holes(MY, self.ev, self.ros, self.candidates,
                                          trades.trade_capacity(sur0, 3))
        self.assertLessEqual(holes_priced["gap"].sum(), holes_plain["gap"].sum() + 1e-9)

    def test_holes_use_realistic_alternatives(self):
        sur = trades.surplus_players(MY, self.ev, self.ros)
        cap = trades.trade_capacity(sur, 3)
        holes = trades.roster_holes(MY, self.ev, self.ros, self.candidates, cap)
        top = holes.iloc[0]
        self.assertEqual(top["slot_label"], "RB2")          # Ray (6/wk) is the weakest starter
        self.assertNotEqual(top["best_alternative"], "Xan")  # the star is out of reach
        self.assertGreater(top["gap"], 0)

    def test_targets_ranked_by_marginal_value_with_flags(self):
        sur = trades.surplus_players(MY, self.ev, self.ros)
        holes = trades.roster_holes(MY, self.ev, self.ros, self.candidates,
                                    trades.trade_capacity(sur, 3))
        owners = {p: "Them" for p in PARTNER.player_ids} | {"x1": "Other", "x2": "Other"}
        targets = trades.find_targets(MY, self.ev, self.ros, holes, self.candidates, self.t,
                                      owners=owners, upcoming_opponent="Them")
        self.assertFalse(targets.empty)
        self.assertTrue((targets["marginal"].diff().dropna() <= 1e-9).all())
        pat = targets.set_index("player_id").loc["p1"]
        self.assertTrue(pat["owner_is_opponent"])
        self.assertEqual(pat["next4"], "Easy")

    def test_packages_prefer_both_improving(self):
        draws = trades.OutcomeDraws(self.t, n_sims=500)
        sur = trades.surplus_players(MY, self.ev, self.ros)
        holes = trades.roster_holes(MY, self.ev, self.ros, self.candidates,
                                    trades.trade_capacity(sur, 3))
        owners = {p: "Them" for p in PARTNER.player_ids}
        targets = trades.find_targets(MY, self.ev, self.ros, holes, list(PARTNER.player_ids),
                                      self.t, owners=owners)
        pk = trades.propose_packages(MY, targets, sur, self.ev, draws, self.t,
                                     rosters={"Them": PARTNER})
        self.assertFalse(pk.empty)
        self.assertTrue((pk["your_change_per_week"] > 0).all())
        if (pk["both_improve"] == True).any():  # noqa: E712 (None = unknown)
            self.assertTrue(pk.iloc[0]["both_improve"])
        self.assertTrue((pk.groupby("get_id").size() <= 2).all())

    def test_unknown_owner_both_improve_is_unknown(self):
        draws = trades.OutcomeDraws(self.t, n_sims=300)
        sur = trades.surplus_players(MY, self.ev, self.ros)
        holes = trades.roster_holes(MY, self.ev, self.ros, self.candidates,
                                    trades.trade_capacity(sur, 3))
        targets = trades.find_targets(MY, self.ev, self.ros, holes, self.candidates, self.t)
        pk = trades.propose_packages(MY, targets, sur, self.ev, draws, self.t)
        self.assertFalse(pk.empty)
        self.assertTrue(pk["both_improve"].isna().all())
        self.assertTrue((pk["their_estimate"] == "approximate").all())
        self.assertTrue(set(pk["type"]) <= {"1-for-1", "2-for-1"})


class TestHints(unittest.TestCase):
    def test_sell_high_buy_low_and_none(self):
        self.assertEqual(trades.streak_hint({"fp_roll3": 25, "projected": 15,
                                             "fp_over_exp_roll6": 5})[0], "Sell high?")
        self.assertEqual(trades.streak_hint({"fp_roll3": 6, "projected": 14,
                                             "fp_over_exp_roll6": -4})[0], "Buy low?")
        self.assertIsNone(trades.streak_hint({"fp_roll3": 15, "projected": 14,
                                              "fp_over_exp_roll6": 0.5}))
        self.assertIsNone(trades.streak_hint({"projected": 14}))


if __name__ == "__main__":
    unittest.main()


class TestPackagesUseWholeRosterAndNeeds(unittest.TestCase):
    def setUp(self):
        self.t = trades.value_table(weekly(), {}, {1: 1.0, 2: 1.0, 3: 1.0})
        self.ev = trades.LineupEvaluator(self.t, SLOTS)
        self.ros = trades.add_trade_prices(trades.ros_values(self.t))
        self.draws = trades.OutcomeDraws(self.t, n_sims=300)

    def test_offer_candidates_mix_surplus_and_starters(self):
        players = pd.DataFrame({"player_id": ["bench", "bench2", "starter", "core"],
                                "ros": [30.0, 20.0, 60.0, 60.0], "price": [30.0, 20.0, 70.0, 70.0],
                                "marginal": [0.0, 0.0, 5.0, 50.0],
                                "is_surplus": [True, True, False, False]})
        offer = trades.offer_candidates(players, n_surplus=1, n_other=1)
        # best surplus by price, and the starter with the highest appeal (70 - 5)
        self.assertEqual(offer["player_id"].tolist(), ["bench", "starter"])

    def test_team_profile_needs_and_strengths(self):
        prof = trades.team_profile(PARTNER, self.ev, trades.ros_values(self.t))
        # The partner has one weak WR (Pip, 7) and an empty WR2: WR is a need
        self.assertIn("WR", prof["needs"])
        deep = trades.team_profile(MY, self.ev, trades.ros_values(self.t))
        self.assertIn("WR", deep["strengths"])            # Will and Wade sit on the bench

    def test_packages_prefer_filling_their_needs(self):
        my_players = trades.surplus_players(MY, self.ev, self.ros)
        targets = pd.DataFrame([{"player_id": "p1", "player_display_name": "Pat", "position": "RB",
                                 "ros": 28.0, "price": 40.0, "premium": 12.0, "owner": "Them",
                                 "owner_is_opponent": False}])
        pk = trades.propose_packages(MY, targets, my_players, self.ev, self.draws, self.t,
                                     rosters={"Them": PARTNER}, per_target=10)
        self.assertFalse(pk.empty)
        self.assertIn("WR", pk.iloc[0]["their_needs"])
        top_fit = pk["fit"].iloc[0]
        same_tier = pk[(pk["both_improve"] == pk["both_improve"].iloc[0])
                       & ((pk["market_balance_per_week"] >= 0) == (pk["market_balance_per_week"].iloc[0] >= 0))]
        self.assertEqual(top_fit, same_tier["fit"].max())
        self.assertTrue(any("WR" in w for w in pk["why"]))
        self.assertTrue((pk["your_change_per_week"] >= trades.MIN_PACKAGE_GAIN).all())

    def test_fair_price_excludes_big_overpays(self):
        my_players = trades.surplus_players(MY, self.ev, self.ros)
        targets = pd.DataFrame([{"player_id": "pt", "player_display_name": "Pia", "position": "TE",
                                 "ros": 27.0, "price": 30.0, "premium": 3.0, "owner": None,
                                 "owner_is_opponent": False}])
        pk = trades.propose_packages(MY, targets, my_players, self.ev, self.draws, self.t,
                                     per_target=50)
        for _, r in pk.iterrows():
            target_wk = 30.0 / 3
            if r["fair_price"]:
                self.assertLessEqual(r["market_balance_per_week"],
                                     trades.OVERPAY_TOLERANCE * target_wk + 1e-9)
                self.assertGreaterEqual(r["market_balance_per_week"], -1e-9)
