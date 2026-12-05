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

    def test_missing_face_is_not_closed(self):             # 수업 원칙: 못 찾은 것 != 눈 감김
        self.j.update(False, False, now=0)
        drowsy, closed = self.j.update(False, False, now=5.0)
        self.assertFalse(drowsy)
        self.assertEqual(closed, 0.0)
        self.assertAlmostEqual(self.j.face_lost_seconds, 5.0)

    def test_face_lost_resets_closed_timer(self):          # 눈 감김 -> 얼굴 사라짐 -> 감김 은 이어붙이지 않는다
        self.j.update(True, False, now=0)
        self.j.update(False, False, now=0.8)
        drowsy, closed = self.j.update(True, False, now=1.2)
        self.assertFalse(drowsy)
        self.assertEqual(closed, 0.0)
        self.assertEqual(self.j.face_lost_seconds, 0.0)

    def test_alert_levels(self):
        self.assertIsNone(self.j.alert_level(False, 0.0))
        self.assertEqual(self.j.alert_level(True, 1.2), "WARNING")
        self.assertEqual(self.j.alert_level(True, 2.5), "PULL_OVER")
        self.assertEqual(self.j.alert_level(True, 1.2, repeated_events=3), "PULL_OVER")
        self.assertEqual(self.j.alert_level(True, 1.2, repeated_events=2), "WARNING")


if __name__ == "__main__":
    unittest.main()
