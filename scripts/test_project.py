import unittest
from action_chunk import decode
from evaluate import strict, verify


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


if __name__ == "__main__":
    unittest.main()
