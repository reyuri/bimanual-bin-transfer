import unittest
import numpy as np

from transfer import anchor, dagger, harness, route1
from transfer.demo import straight_policy
from transfer.scene import Scene, GOAL, ramp


class GeometryTests(unittest.TestCase):
    def test_pose_and_grasps(self):
        k = np.array([[500., 0, 320], [0, 510, 240], [0, 0, 1]])
        xy = np.array([[-.1, -.2], [.1, -.2], [.1, .2], [-.1, .2]])
        expected = np.array([[0, -1., 0], [1., 0, 0], [0, 0, 1.]])
        t = np.array([.05, -.02, 1.4])
        p = (xy @ expected[:, :2].T + t) @ k.T
        r, center = route1.planar_pose(xy, p[:, :2] / p[:, 2:], k)
        np.testing.assert_allclose(r, expected, atol=1e-8)
        np.testing.assert_allclose(center, t)
        hands = route1.grasp_targets(r, center, .1)
        np.testing.assert_allclose(hands.mean(0), t)
        self.assertAlmostEqual(np.linalg.norm(hands[0]-hands[1]), .2)
        with self.assertRaises(ValueError):
            route1.planar_pose(xy, np.zeros_like(xy), k)

    def test_tracker_and_handoff(self):
        tracker = route1.RimTracker()
        self.assertEqual(tracker.update(96, 4), (0., 160))
        self.assertEqual(tracker.update(160, 20), (.02, 176))
        self.assertEqual(tracker.update(176, 35), (.02, 176))
        self.assertEqual(tracker.update(192, 0), (.02, 176))
        policy = np.ones((40, 20))
        result = route1.route_chunk(540, 280, 160, np.zeros(20), np.zeros((40, 18)),
                                    policy, (-1., 1.))
        self.assertAlmostEqual(result[0, 7], .12)
        self.assertAlmostEqual(result[12, 0], .5)
        np.testing.assert_array_equal(result[24:], policy[24:])


class ReplayTests(unittest.TestCase):
    def test_preview_isolation_and_horizon(self):
        s = Scene()
        p = ramp(s.data.ctrl, s.ik(GOAL, .041), 40)
        self.assertEqual(harness.preview(s, p, 16).reason, "ok")
        self.assertEqual(harness.preview(s, p, 40).reason, "contact")
        self.assertEqual(s.data.time, 0)
        self.assertFalse(s.collision)
        np.testing.assert_array_equal(s.data.qpos, 0.)
        p[0, 0] = np.nan
        self.assertEqual(harness.select(s, p)[0], "blocked")
        self.assertEqual(harness.select(s, p, [np.zeros_like(p)])[0], "resample")

    def test_takeover(self):
        for mass in (2, 5, 10):
            self.assertFalse(harness.run(Scene(mass), False)[0])
            ok, events = harness.run(Scene(mass))
            self.assertTrue(ok)
            self.assertTrue({"lift", "center", "lower", "hold"} <= set(events))
        self.assertFalse(harness.run(Scene(), budget=1)[0])

    def test_gate_alone_is_not_placement(self):
        s = Scene()
        ok, counts = harness.run(s, gate=True, placement=False)
        self.assertFalse(ok)
        self.assertFalse(s.collision)
        self.assertEqual(counts["blocked"], 1)
        self.assertTrue(harness.run(Scene(), gate=False, placement=True)[0])
        with self.assertRaises(ValueError):
            harness.preview(Scene(), np.zeros((16, 1)))

    def test_collect_and_split(self):
        fit = {"a"}
        windows = dagger.collect(Scene(), "a", fit, straight_policy)
        self.assertTrue(windows)
        self.assertEqual(windows[0].commands.shape, (40, 4))
        self.assertGreater(windows[0].issued[0], 0.)
        with self.assertRaises(ValueError):
            dagger.collect(Scene(), "test", fit, straight_policy)

    def test_robot_bank(self):
        prev = np.zeros(20)
        commands = np.zeros((48, 20))
        commands[:, 0] = np.arange(48) * .005
        metrics = dict(error=False, illegal_substeps=0, protocol=True, stable_s=2.,
                       clearance_m=.012, states=np.zeros((48, 20)))
        def query():
            return dagger.admit_robot_plan("train", {"train"}, prev, commands, lambda _: metrics)
        windows = query()
        self.assertEqual(len(windows), 2)
        np.testing.assert_array_equal(windows[1].issued, commands[7])
        metrics["illegal_substeps"] = 1
        self.assertFalse(query())
        commands[0, 1] = .04
        self.assertFalse(dagger.continuous(prev, commands))


class AnchorTests(unittest.TestCase):
    def test_measured_anchor_sinks_with_load_and_replanning(self):
        for mass in (2., 10.):
            _, held = anchor.hold(mass, 16, "issued", seconds=1.)
            self.assertLess(abs(held).max(), .5)
        drop = {(m, e): anchor.hold(m, e, "measured", seconds=1.)[1][-1] for m in (2., 10.) for e in (5, 16)}
        self.assertGreater(drop[10., 5], 2*drop[2., 5])
        self.assertGreater(drop[10., 5], 2*drop[10., 16])
        with self.assertRaises(ValueError):
            anchor.hold(2., 5, "goal")


class LabelTimingTests(unittest.TestCase):
    def test_only_converging_windows_after_the_turn(self):
        residual = np.r_[np.full(30, 20.), 20*np.exp(-np.arange(90)/25)]
        ticks = dagger.label_ticks(residual, 30)
        self.assertEqual(ticks[0], 33)
        self.assertTrue(all(residual[t+40] <= .35*residual[t] for t in ticks))
        self.assertEqual(dagger.label_ticks(np.linspace(20, 15, 120), 10), [])
        with self.assertRaises(ValueError):
            dagger.label_ticks([1., np.nan], 0)
