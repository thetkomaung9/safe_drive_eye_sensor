import unittest

import cv2
import numpy as np

import eye_state
import face_id
from alarm import Alarm
from detector import FaceEyeDetector
from unittest import mock

FACE = (100, 80, 200, 200)   # x, y, w, h


def fake_face(eyes_open, seed=0):
    """합성 얼굴: 눈 뜸 = 눈 영역에 무늬가 많음, 눈 감김 = 눈 영역이 매끈함"""
    rng = np.random.default_rng(seed)
    img = np.full((400, 500), 150, np.uint8)
    img[FACE[1]:FACE[1] + FACE[3], FACE[0]:FACE[0] + FACE[2]] = rng.integers(130, 170, (200, 200))
    for x, y, w, h in eye_state.eye_boxes(FACE, eye_state.DEFAULT_LAYOUT):
        if eyes_open:
            img[y:y + h, x:x + w] = rng.integers(20, 230, (h, w))
        else:
            img[y:y + h, x:x + w] = 140
    return img


class EyeStateTest(unittest.TestCase):
    def test_open_scores_higher_than_closed(self):
        o = eye_state.compute_features(fake_face(True), FACE, eye_state.DEFAULT_LAYOUT)
        c = eye_state.compute_features(fake_face(False), FACE, eye_state.DEFAULT_LAYOUT)
        self.assertGreater(o["std"], c["std"])

    def test_calibrate_picks_best_feature_and_threshold_between_means(self):
        open_f = [{"std": 0.5 + i * 0.001, "sobel": 1.0, "dark": 0.03 + i * 0.0001} for i in range(20)]
        closed_f = [{"std": 0.4 + i * 0.001, "sobel": 1.0, "dark": 0.01 + i * 0.0001} for i in range(20)]
        r = eye_state.calibrate(open_f, closed_f)
        self.assertIn(r["feature"], ("std", "dark"))
        self.assertTrue(r["closed_mean"] < r["threshold"] < r["open_mean"])
        self.assertGreater(r["quality"], 5)

    def test_openness_classifies_after_calibration(self):
        o = [eye_state.compute_features(fake_face(True, s), FACE, eye_state.DEFAULT_LAYOUT) for s in range(20)]
        c = [eye_state.compute_features(fake_face(False, s), FACE, eye_state.DEFAULT_LAYOUT) for s in range(20)]
        r = eye_state.calibrate(o, c)
        eo = eye_state.EyeOpenness(eye_state.DEFAULT_LAYOUT, r["feature"], r["threshold"])
        for s in range(6):
            opened = eo.update(fake_face(True, 100 + s), FACE)[0]
        self.assertTrue(opened)
        eo.reset()
        for s in range(6):
            closed = eo.update(fake_face(False, 100 + s), FACE)[0]
        self.assertFalse(closed)

    def test_layout_uses_defaults_when_few_eyes_found(self):
        self.assertEqual(eye_state.eye_layout_from_detections([(FACE, [])]), eye_state.DEFAULT_LAYOUT)


class FaceIdTest(unittest.TestCase):
    def test_vote(self):
        v = face_id.FaceIdentifier.vote
        self.assertEqual(v([(1, 40.0)] * 10, 80.0)[0], 1)
        self.assertIsNone(v([(1, 95.0)] * 10, 80.0)[0])                      # 너무 다름 -> 모르는 사람
        self.assertIsNone(v([(1, 40.0)] * 5 + [(2, 40.0)] * 5, 80.0)[0])     # 의견이 갈림
        self.assertEqual(v([], 80.0), (None, None))

    def test_png_roundtrip(self):
        img = np.random.default_rng(0).integers(0, 255, (100, 100), dtype=np.uint8)
        np.testing.assert_array_equal(face_id.decode_png(face_id.encode_png(img)), img)

    @unittest.skipUnless(hasattr(cv2, "face"), "opencv-contrib-python 필요")
    def test_lbph_tells_two_people_apart(self):
        rng = np.random.default_rng(1)
        a, b = rng.integers(0, 255, (100, 100), dtype=np.uint8), rng.integers(0, 255, (100, 100), dtype=np.uint8)
        noisy = lambda x: np.clip(x.astype(int) + rng.integers(-8, 8, x.shape), 0, 255).astype(np.uint8)
        ident = face_id.FaceIdentifier([noisy(a) for _ in range(5)] + [noisy(b) for _ in range(5)], [1] * 5 + [2] * 5)
        self.assertEqual(ident.predict(noisy(a))[0], 1)
        self.assertEqual(ident.predict(noisy(b))[0], 2)


class DetectorTest(unittest.TestCase):
    def test_blank_frame_has_no_face(self):
        face, eyes = FaceEyeDetector().detect(np.zeros((480, 640, 3), np.uint8))
        self.assertIsNone(face)
        self.assertEqual(eyes, [])


class AlarmTest(unittest.TestCase):
    def test_cooldown_and_invalid_level(self):
        with mock.patch.object(Alarm, "_beep"), mock.patch.object(Alarm, "_speak"):
            a = Alarm(cooldown=60)
            self.assertFalse(a.alert("NOPE"))
            self.assertTrue(a.alert(Alarm.WARNING))
            self.assertFalse(a.alert(Alarm.WARNING))             # 쿨다운 중
            self.assertTrue(a.alert(Alarm.PULL_OVER))            # 다른 단계는 따로 계산
            a._queue.join()                                      # 백그라운드 스레드가 끝날 때까지 기다림 (소리 방지)


if __name__ == "__main__":
    unittest.main()
