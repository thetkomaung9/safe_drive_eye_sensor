"""EAR (Eye Aspect Ratio) - MediaPipe Face Landmarker 의 눈 랜드마크 6점으로 눈 뜸/감김을 잰다.

EAR = ( |P2-P6| + |P3-P5| ) / ( 2 * |P1-P4| )      눈을 뜨면 커지고 감으면 작아진다.
Haar/Sobel 방식은 '눈 영역의 밝기 무늬'를 보지만, 이 방식은 눈꺼풀 '모양(기하)'을 직접 잰다.
참고: 수업 자료(졸음운전 감지: 눈 검출에서 상태 판정까지)의 EAR 설명, MediaPipe Face Landmarker."""
import os
import time
from collections import deque

import cv2
import numpy as np

from config import EAR_MODEL_PATH

# Face Landmarker 478점 중 눈 6점 (P1, P2, P3, P4, P5, P6 순서)
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def eye_aspect_ratio(points):
    """(6,2) 픽셀 좌표 -> EAR"""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (6, 2):
        raise ValueError("EAR 계산에는 (x, y) 점 6개가 필요합니다")
    horizontal = np.linalg.norm(p[0] - p[3])
    if horizontal <= 1e-8:
        return float("nan")
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * horizontal))


def eye_box(points, pad=0.3):
    """눈 6점을 감싸는 상자 (x, y, w, h) - 화면에 그리기용"""
    p = np.asarray(points)
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    w, h = x1 - x0, max(y1 - y0, 1.0)
    px, py = w * pad, max(h * pad, 3)
    return int(x0 - px), int(y0 - py), int(w + 2 * px), int(h + 2 * py)


class LandmarkEAR:
    """웹캠 프레임 -> (EAR, 눈 점 2개). 얼굴이 없으면 (None, [])"""

    def __init__(self, model_path=EAR_MODEL_PATH):
        if not os.path.exists(model_path):
            raise RuntimeError(f"모델 파일이 없습니다: {model_path}\n다운로드: {MODEL_URL}")
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("mediapipe 가 설치돼 있지 않습니다: pip install \"mediapipe>=0.10.14,<0.11\"") from exc
        self._mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._t0, self._last_ms = time.monotonic(), -1

    def measure(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        ms = max(int((time.monotonic() - self._t0) * 1000), self._last_ms + 1)   # 시간은 계속 증가해야 함
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)
        if not result.face_landmarks:
            return None, []
        lm = result.face_landmarks[0]
        eyes = [np.array([(lm[i].x * w, lm[i].y * h) for i in idx]) for idx in (LEFT_EYE, RIGHT_EYE)]
        return float(np.mean([eye_aspect_ratio(e) for e in eyes])), eyes

    def close(self):
        self._landmarker.close()


def calibrate_ear(open_ears, closed_ears):
    """눈 뜸/감김 EAR 샘플로 이 사람의 기준값을 구한다.
    - 깜박임 프레임(뜬 구간의 아래 10%)과 반응 지연 프레임(감은 구간의 위 10%)은 버린다.
    - 기준값 = 두 중앙값의 중간   - 품질 d' = 두 평균의 거리 / 표준편차"""
    o = np.sort(np.asarray(open_ears, float))
    c = np.sort(np.asarray(closed_ears, float))
    o = o[int(len(o) * 0.10):] if len(o) >= 10 else o
    c = c[:max(int(len(c) * 0.90), 1)] if len(c) >= 10 else c
    mo, mc = float(np.median(o)), float(np.median(c))
    so, sc = float(o.std()) + 1e-6, float(c.std()) + 1e-6
    threshold = float(np.clip((mo + mc) / 2, 0.08, 0.35))      # 두 중앙값의 한가운데 (표준편차가 작은 쪽으로 쏠리지 않게)
    quality = (mo - mc) / float(np.sqrt((so ** 2 + sc ** 2) / 2))
    return {"threshold": threshold, "open_mean": mo, "closed_mean": mc, "quality": float(quality)}


class EarOpenness:
    """운전 중 EAR 로 눈 뜸/감김 판단 (최근 N프레임 중간값으로 떨림 줄임)"""

    def __init__(self, threshold, smooth=3):
        self.threshold = threshold
        self.history = deque(maxlen=max(int(smooth), 1))

    def update(self, ear):
        """반환: (눈 떴는가, 부드럽게 한 EAR)"""
        self.history.append(ear)
        value = float(np.median(self.history))
        return value >= self.threshold, value

    def reset(self):
        self.history.clear()
