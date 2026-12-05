import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ear_state
from database import EventDB


def eye(height):
    """가로 40, 세로 height 인 눈 6점 (P1..P6)"""
    return np.array([[0, 0], [13, -height / 2], [27, -height / 2], [40, 0], [27, height / 2], [13, height / 2]], float)


class TestEAR(unittest.TestCase):
    def test_open_greater_than_closed(self):
        self.assertGreater(ear_state.eye_aspect_ratio(eye(12)), ear_state.eye_aspect_ratio(eye(2)))

    def test_known_value(self):             # (12+12)/(2*40) = 0.3
        self.assertAlmostEqual(ear_state.eye_aspect_ratio(eye(12)), 0.3)

    def test_scale_invariant(self):         # 얼굴이 카메라에 가까워져도 EAR 은 같다
        self.assertAlmostEqual(ear_state.eye_aspect_ratio(eye(12)), ear_state.eye_aspect_ratio(eye(12) * 3))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            ear_state.eye_aspect_ratio(np.zeros((4, 2)))

    def test_calibrate_separates(self):
        rng = np.random.default_rng(0)
        r = ear_state.calibrate_ear(rng.normal(0.30, 0.02, 60), rng.normal(0.10, 0.02, 40))
        self.assertTrue(0.10 < r["threshold"] < 0.30)
        self.assertGreater(r["quality"], 3.0)

    def test_calibrate_poor_when_overlap(self):
        rng = np.random.default_rng(1)
        r = ear_state.calibrate_ear(rng.normal(0.25, 0.04, 60), rng.normal(0.24, 0.04, 40))
        self.assertLess(r["quality"], 1.0)

    def test_openness_smoothing_ignores_single_spike(self):
        o = ear_state.EarOpenness(0.2, smooth=3)
        o.update(0.3); o.update(0.3)
        self.assertTrue(o.update(0.05)[0])      # 한 프레임 튀어도 중간값은 뜬 상태

    def test_openness_closed(self):
        o = ear_state.EarOpenness(0.2, smooth=1)
        self.assertFalse(o.update(0.1)[0])

    def test_missing_model_message(self):
        with self.assertRaises(RuntimeError):
            ear_state.LandmarkEAR("no_such_model.task")


class TestEarDB(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "t.db")
        self.db = EventDB(self.path)

    def tearDown(self):
        self.db.close()

    def test_save_get(self):
        d = self.db.add_driver("a")
        self.assertIsNone(self.db.get_ear_profile(d))
        self.db.save_ear_profile(d, 0.2, 0.3, 0.1, 4.0)
        self.assertAlmostEqual(self.db.get_ear_profile(d)["threshold"], 0.2)

    def test_reenroll_and_delete_clear(self):
        d = self.db.add_driver("a")
        self.db.save_ear_profile(d, 0.2, 0.3, 0.1, 4.0)
        self.db.add_driver("a")
        self.assertIsNone(self.db.get_ear_profile(d))
        self.db.save_ear_profile(d, 0.2, 0.3, 0.1, 4.0)
        self.db.delete_driver(d)
        self.assertIsNone(self.db.get_ear_profile(d))


if __name__ == "__main__":
    unittest.main()
