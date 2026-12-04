"""눈 뜸/감김 측정 (운전자마다 따로 보정)
- 눈 영역에서 3가지 특징(std, sobel, dark)을 계산한다.
- 등록할 때 '눈 뜸'과 '눈 감김' 두 상태를 찍어서, 그 사람에게 가장 잘 구분되는 특징과 기준값을 DB에 저장한다."""
from collections import deque

import cv2
import numpy as np

from config import MIN_QUALITY  # noqa: F401  (d' 가 이 값보다 작으면 기본 방식으로 돌아감)

FEATURES = ("std", "sobel", "dark")
# 얼굴 상자 안에서 눈의 기본 위치 (x, y, w, h 비율). 검출된 눈이 있으면 그 사람 값으로 대체한다.
DEFAULT_LAYOUT = {"left": [0.15, 0.28, 0.30, 0.18], "right": [0.55, 0.28, 0.30, 0.18]}


def eye_layout_from_detections(samples):
    """samples: [(face, eyes), ...] -> 사람 고유의 눈 위치 비율. 눈이 5번 미만 잡힌 쪽은 기본값 사용."""
    found = {"left": [], "right": []}
    for (fx, fy, fw, fh), eyes in samples:
        for (ex, ey, ew, eh) in eyes:
            side = "left" if (ex + ew / 2 - fx) < fw / 2 else "right"
            found[side].append([(ex - fx) / fw, (ey - fy) / fh, ew / fw, eh / fh])
    layout = {}
    for side in ("left", "right"):
        layout[side] = np.median(found[side], axis=0).round(3).tolist() if len(found[side]) >= 5 \
            else DEFAULT_LAYOUT[side]
    return layout


def eye_boxes(face, layout):
    """얼굴 좌표 + 눈 위치 비율 -> 화면상의 눈 상자 2개"""
    fx, fy, fw, fh = [int(v) for v in face]
    return [(int(fx + rx * fw), int(fy + ry * fh), max(int(rw * fw), 4), max(int(rh * fh), 4))
            for rx, ry, rw, rh in (layout["left"], layout["right"])]


def compute_features(gray, face, layout):
    """눈 영역의 특징값 3개를 계산 (얼굴 전체 값으로 나눠서 조명 영향을 줄임). 값이 클수록 눈이 떠 있음."""
    fx, fy, fw, fh = [int(v) for v in face]
    face_img = cv2.resize(gray[fy:fy + fh, fx:fx + fw], (100, 100))
    face_std = float(face_img.std()) + 1e-6
    face_sobel = float(np.abs(cv2.Sobel(face_img, cv2.CV_32F, 0, 1, ksize=3)).mean()) + 1e-6
    dark_level = np.percentile(face_img, 15)
    out = {k: [] for k in FEATURES}
    for (x, y, w, h) in eye_boxes(face, layout):
        roi = gray[max(y, 0):y + h, max(x, 0):x + w]
        if roi.size == 0:
            continue
        roi = cv2.resize(roi, (32, 16))
        out["std"].append(float(roi.std()) / face_std)
        out["sobel"].append(float(np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)).mean()) / face_sobel)
        out["dark"].append(float((roi < dark_level).mean()))
    if not out["std"]:
        return None
    return {k: float(np.mean(v)) for k, v in out.items()}


def calibrate(open_feats, closed_feats):
    """눈 뜸/감김 샘플로 이 사람에게 가장 잘 맞는 특징과 기준값을 고른다.
    품질 d' = 두 평균의 거리 / 표준편차 (클수록 잘 구분됨)"""
    best = None
    for name in FEATURES:
        o = np.array([f[name] for f in open_feats]); c = np.array([f[name] for f in closed_feats])
        mo, mc, so, sc = o.mean(), c.mean(), o.std() + 1e-6, c.std() + 1e-6
        d = (mo - mc) / np.sqrt((so ** 2 + sc ** 2) / 2)
        if best is None or d > best["quality"]:
            best = {"feature": name, "quality": float(d),
                    "threshold": float((mo * sc + mc * so) / (so + sc)),   # 두 평균 사이, 표준편차 비율로 가중
                    "open_mean": float(mo), "closed_mean": float(mc)}
    return best


class EyeOpenness:
    """운전 중 실시간으로 눈 뜸/감김 판단 (최근 5프레임의 중간값으로 깜빡임 노이즈 줄임)"""

    def __init__(self, layout, feature, threshold):
        self.layout, self.feature, self.threshold = layout, feature, threshold
        self.history = deque(maxlen=5)

    def update(self, gray, face):
        """반환: (눈 떴는가, 점수, 눈 상자 2개)"""
        feats = compute_features(gray, face, self.layout)
        boxes = eye_boxes(face, self.layout)
        if feats is None:
            return True, 0.0, boxes
        self.history.append(feats[self.feature])
        score = float(np.median(self.history))
        return score >= self.threshold, score, boxes

    def reset(self):
        self.history.clear()
