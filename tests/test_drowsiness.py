import unittest

from drowsiness import DrowsinessJudge


class DrowsinessJudgeTest(unittest.TestCase):
    def setUp(self):
        self.j = DrowsinessJudge(limit_sec=1.0, pull_over_sec=2.5, repeat_event_limit=3)

    def test_eyes_visible_is_not_drowsy(self):
        self.assertEqual(self.j.update(True, True, now=0), (False, 0.0))

    def test_short_closure_is_a_blink(self):
        self.j.update(True, False, now=0)
        drowsy, closed = self.j.update(True, False, now=0.4)
        self.assertFalse(drowsy)
        self.assertAlmostEqual(closed, 0.4)

    def test_long_closure_is_drowsy(self):
        self.j.update(True, False, now=0)
        self.assertTrue(self.j.update(True, False, now=1.0)[0])

    def test_opening_eyes_resets_timer(self):
        self.j.update(True, False, now=0)
        self.j.update(True, True, now=0.9)
        drowsy, closed = self.j.update(True, False, now=1.5)
        self.assertFalse(drowsy)
        self.assertEqual(closed, 0.0)

    def test_missing_face_counts_as_closed(self):          # 고개를 숙이거나 돌린 경우
        self.j.update(False, False, now=0)
        self.assertTrue(self.j.update(False, False, now=1.2)[0])

    def test_alert_levels(self):
        self.assertIsNone(self.j.alert_level(False, 0.0))
        self.assertEqual(self.j.alert_level(True, 1.2), "WARNING")
        self.assertEqual(self.j.alert_level(True, 2.5), "PULL_OVER")
        self.assertEqual(self.j.alert_level(True, 1.2, repeated_events=3), "PULL_OVER")
        self.assertEqual(self.j.alert_level(True, 1.2, repeated_events=2), "WARNING")


if __name__ == "__main__":
    unittest.main()
