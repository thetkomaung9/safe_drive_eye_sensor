import unittest

from vehicle import Vehicle


def run(v, seconds, dt=1 / 30):
    for _ in range(int(seconds / dt)):
        v.update(dt)


class VehicleTest(unittest.TestCase):
    def test_starts_driving_in_lane(self):
        v = Vehicle()
        self.assertEqual((v.state, v.hazard), (Vehicle.CRUISE, False))
        self.assertEqual(v.x, Vehicle.LANE_X)

    def test_emergency_turns_hazard_on_first(self):
        v = Vehicle()
        self.assertTrue(v.trigger_emergency())
        run(v, 1.0)
        self.assertEqual(v.state, Vehicle.SIGNALING)
        self.assertTrue(v.hazard)
        self.assertEqual(v.x, Vehicle.LANE_X)              # 아직 차선을 바꾸지 않음
        self.assertGreater(v.speed, 20)                     # 속도 유지

    def test_full_sequence_stops_on_shoulder(self):
        v = Vehicle()
        v.trigger_emergency()
        states = []
        for _ in range(30 * 30):
            v.update(1 / 30)
            if not states or states[-1] != v.state:
                states.append(v.state)
        self.assertEqual(states, [Vehicle.SIGNALING, Vehicle.PULLING_OVER, Vehicle.STOPPED])
        self.assertEqual(v.speed, 0.0)
        self.assertAlmostEqual(v.x, Vehicle.SHOULDER_X, delta=0.25)
        self.assertTrue(v.hazard)                           # 정차 후에도 비상등 유지

    def test_does_not_stop_in_the_lane(self):
        v = Vehicle()
        v.trigger_emergency()
        run(v, 6.0)                                         # 이동 중
        self.assertEqual(v.state, Vehicle.PULLING_OVER)
        self.assertGreaterEqual(v.speed, v.creep_speed - 1e-6)

    def test_second_trigger_is_ignored(self):
        v = Vehicle()
        self.assertTrue(v.trigger_emergency())
        self.assertFalse(v.trigger_emergency())

    def test_driver_can_cancel_before_stop(self):
        v = Vehicle()
        v.trigger_emergency()
        run(v, 5.0)
        self.assertTrue(v.cancel())
        self.assertEqual((v.state, v.hazard), (Vehicle.CRUISE, False))
        run(v, 15.0)
        self.assertAlmostEqual(v.x, Vehicle.LANE_X, delta=0.1)   # 원래 차선으로 복귀

    def test_cannot_cancel_after_stopped(self):
        v = Vehicle()
        v.trigger_emergency()
        run(v, 30.0)
        self.assertEqual(v.state, Vehicle.STOPPED)
        self.assertFalse(v.cancel())
        v.reset()
        self.assertEqual(v.state, Vehicle.CRUISE)


if __name__ == "__main__":
    unittest.main()
