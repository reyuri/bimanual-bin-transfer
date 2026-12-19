import unittest
if __package__:
    from .action_chunk import decode
    from .evaluate import strict, verify, references, read
else:
    from action_chunk import decode
    from evaluate import strict, verify, references, read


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


if __name__ == "__main__":
    unittest.main()
