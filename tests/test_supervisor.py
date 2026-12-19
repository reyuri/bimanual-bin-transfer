import unittest
from transfer.supervisor import Supervisor, Telemetry


class SupervisorTests(unittest.TestCase):
    def test_empty_lift(self):
        fsm = Supervisor()
        signal = Telemetry(210, False, True, empty_lift=True)
        for _ in range(2):
            for phase in ("open", "lift", "align", "descend", "close"):
                self.assertEqual(fsm.decide(signal), phase)
                fsm.account(phase, 10)
        self.assertEqual(fsm.decide(signal), "stop")

    def test_torque_and_hold(self):
        fsm = Supervisor()
        self.assertEqual(fsm.decide(Telemetry(200, True, False, waist_torque=-95)), "place")
        fsm.account("place", 10)
        self.assertEqual(fsm.decide(Telemetry(210, True, False)), "place")
        self.assertEqual(fsm.decide(Telemetry(230, True, False, floor=True,
                                              over_opening=True)), "release_retract")
        self.assertEqual(fsm.decide(Telemetry(245, False, False, stable_s=.14,
                                              hand_clearance=.04)), "hold")
