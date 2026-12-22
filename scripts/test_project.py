import unittest
if __package__:
    from .action_chunk import decode
    from .evaluate import ROOT, strict, verify, references, read
    from . import build_explorer, stats
else:
    from action_chunk import decode
    from evaluate import ROOT, strict, verify, references, read
    import build_explorer
    import stats


class ContractTests(unittest.TestCase):
    def test_anchor_and_grippers(self):
        result = decode([[0.01] * 20 for _ in range(40)], [1.] * 20)
        self.assertAlmostEqual(result[39][0], 1.01)
        for j in [7, 15]:
            self.assertEqual(result[0][j], 0.01)

    def test_overlap(self):
        prev = [[0.] * 20 for _ in range(40)]
        prev[16][0] = 0.5
        out = decode([[1.] * 20 for _ in range(40)], [0.] * 20, prev)
        self.assertAlmostEqual(out[0][0], 0.6)
        self.assertEqual(out[4][0], 1.)
        self.assertEqual(out[0][7], 1.)

    def test_strict(self):
        row = dict(error=0, steps=800, protocol=1, illegal_substeps=0, stable_s=2.)
        self.assertTrue(strict(row))
        for k, v in dict(error=1, steps=799, protocol=0, illegal_substeps=1, stable_s=1.99).items():
            self.assertFalse(strict({**row, k: v}))

    def test_archive(self):
        rows = verify()
        self.assertEqual(sum(map(strict, rows)), 488)
        self.assertEqual(sum(int(r["place_steps"]) > 0 for r in rows), 500)
        refs, paired, fh = references(rows)
        self.assertEqual(len(paired), 210)
        self.assertEqual(len(fh), 140)
        self.assertEqual([sum(int(r["strict"]) for r in refs if r["kg"] == k and
                              r["system"] == m) for k, m in
                          [("2","pi05"), ("2","R1"), ("5","pi05"), ("5","R1"), ("10","R1")]],
                         [61, 113, 38, 90, 20])
        for kg, expected in [("2", (27, 29)), ("5", (22, 24))]:
            self.assertEqual(tuple(sum(strict(r) for r in paired if r["kg"] == kg and
                                       r["system"] == "R1" and r["condition"] == c)
                                   for c in ("none", "after")), expected)
        heavy = [r for r in rows if r["kg"] == "10"]
        self.assertEqual([sum(strict(r) for r in heavy if r["slot"] == s) for s in "123"],
                         [37, 36, 35])
        self.assertEqual([sum(strict(r) for r in heavy if r["height_mm"] == h)
                          for h in ("400", "540", "680")], [28, 41, 39])

    def test_duplicate_baseline(self):
        paired = read("paired_baselines.csv")
        paired[1] = paired[0]
        with self.assertRaises(ValueError):
            references(verify(), paired)

    def test_wrong_dynamic_seed(self):
        rows = read("rollouts.csv")
        next(r for r in rows if r["condition"] == "none")["seed"] = "-1"
        with self.assertRaises(ValueError):
            verify(rows)


class EvidenceTests(unittest.TestCase):
    def test_policy_swap(self):
        rows = read("policy_swap.csv")
        self.assertEqual(len({(r["kg"], r["case"], r["slot"]) for r in rows}), 240)
        for kg, base in (("2", 96), ("5", 93)):
            sub = [r for r in rows if r["kg"] == kg]
            self.assertEqual(sum(int(r["base_strict"]) for r in sub), base)
            self.assertEqual(sum(int(r["harness_strict"]) for r in sub), 120)
            self.assertFalse(any(int(r["harness_illegal"]) for r in sub))

    def test_events_match_the_scored_trials(self):
        key = ("kg", "condition", "case", "slot")
        events = {tuple(r[k] for k in key): r for r in read("stage_events.csv")}
        rows = verify()
        self.assertEqual(set(events), {tuple(r[k] for k in key) for r in rows})
        for r in rows:
            e = events[tuple(r[k] for k in key)]
            times = [float(e[k]) for k in ("grasp_s", "lift_s", "rest_s", "release_s", "retract_s") if e[k]]
            self.assertEqual(times, sorted(times))
            if strict(r):
                self.assertEqual(len(times), 5)

    def test_explorer_is_current(self):
        self.assertEqual((ROOT / "docs" / "episodes.js").read_text(encoding="utf-8"), build_explorer.pack())

    def test_figures_exist(self):
        for page, lang in (("README.md", "zh"), ("README.en.md", "en")):
            text = (ROOT / page).read_text(encoding="utf-8")
            for name in ("results", "system", "thor", "execution", "timeline", "heavy"):
                for theme in ("light", "dark"):
                    path = f"assets/fig/{name}.{lang}.{theme}.svg"
                    self.assertIn(path, text)
                    self.assertTrue((ROOT / path).is_file())


class StatisticsTests(unittest.TestCase):
    def test_intervals(self):
        lo, hi = stats.wilson(108, 120)
        self.assertAlmostEqual(lo, .833, 3)
        self.assertAlmostEqual(hi, .942, 3)
        self.assertEqual(stats.mcnemar(0, 0), 1.)
        self.assertAlmostEqual(stats.mcnemar(10, 0), 2/1024)
        self.assertAlmostEqual(stats.mcnemar(1, 3), .625)

    def test_scene_counts(self):
        self.assertEqual(stats.paired("2"), (14, 0, (10, 0, 35)))
        self.assertEqual(stats.paired("5"), (24, 0, (17, 0, 35)))
        repeated = [(s, s < 5) for s in range(10) for _ in range(3)]
        lo, hi = stats.by_scene(repeated)
        self.assertLess(lo, stats.wilson(15, 30)[0])


if __name__ == "__main__":
    unittest.main()
