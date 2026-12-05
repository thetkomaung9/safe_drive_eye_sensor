"""교육용 눈 감김·졸음 징후 탐지 데모. 실제 운전자 안전 장치에 사용 금지.

실행: python drowsiness_demo.py --camera 0
옵션: --video sample.mp4, --threshold 0.21, --window 10
키: q 종료 / c 개인화 캘리브레이션(눈을 뜨고 5초) / +/- EAR 임계값 변경
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

# MediaPipe Tasks Face Landmarker 478 랜드마크의 6점 인덱스
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def eye_aspect_ratio(points: np.ndarray) -> float:
    """(6,2) 픽셀 좌표 입력, EAR 반환"""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (6, 2):
        raise ValueError("EAR requires exactly 6 (x,y) landmark coordinates")
    horizontal = np.linalg.norm(p[0] - p[3])
    if horizontal <= 1e-8:
        return float("nan")
    return float((np.linalg.norm(p[1] - p[5]) +
                  np.linalg.norm(p[2] - p[4])) / (2 * horizontal))


def landmarks_to_eye(face_landmarks, indices, width, height):
    return np.array([(face_landmarks[i].x * width,
                      face_landmarks[i].y * height) for i in indices], dtype=float)


@dataclass
class State:
    ear: float | None
    closed: bool
    closed_seconds: float
    perclos_proxy: float | None
    warning: bool
    available_seconds: float


class TemporalDetector:
    """관찰 구간 [t-window,t]의 'EAR 임계값 미만' 시간을 적분.

    엄밀한 PERCLOS-80 (눈꺼풀 >=80% 폐쇄)은 아니며, 여기서는
    EAR로 정의한 '닫힘'의 시간 비율 = 교육용 PERCLOS 대용 지표이다.
    """
    def __init__(self, threshold=0.21, hold=1.0, window=10.0, ratio=0.35):
        self.threshold = threshold
        self.hold = hold
        self.window = window
        self.ratio = ratio
        self.closed_start = None
        self.last_time = None
        self.last_closed = None
        self.segments = deque()  # [start,end,closed] segments

    def reset(self):
        self.closed_start = None
        self.last_time = None
        self.last_closed = None
        self.segments.clear()

    def update(self, ear: float, now: float) -> State:
        if not np.isfinite(ear):
            self.reset()
            return State(None, False, 0, None, False, 0)
        closed = bool(ear < self.threshold)
        if self.last_time is not None:
            dt = now - self.last_time
            if dt < 0 or dt > 1.0:  # 프레임 중단 시 시간 누적 방지
                self.reset()
            elif dt > 0:
                # 직전 상태가 지난 프레임 구간에 지속되었다고 근사
                self.segments.append((self.last_time, now, self.last_closed))
        self.last_time = now
        self.last_closed = closed
        if closed:
            if self.closed_start is None:
                self.closed_start = now
            duration = max(0.0, now - self.closed_start)
        else:
            self.closed_start = None
            duration = 0.0

        start = now - self.window
        while self.segments and self.segments[0][1] <= start:
            self.segments.popleft()
        valid = sum(max(0., b-max(a, start)) for a,b,_ in self.segments)
        close_time = sum(max(0., b-max(a, start)) for a,b,c in self.segments if c)
        proxy = close_time/valid if valid > 0 else None
        # 초반 표본으로 35% 경고가 쉽게 나오지 않도록 전체 관찰구간이 확보되었을 때에만 발동
        ratio_warn = valid >= self.window * 0.95 and proxy is not None and proxy >= self.ratio
        warning = duration >= self.hold or ratio_warn
        return State(ear, closed, duration, proxy, warning, valid)


def put(frame, text, x, y, color=(240, 240, 240), size=0.7, thick=2):
    cv2.putText(frame, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                size, (0,0,0), thick+3, cv2.LINE_AA)
    cv2.putText(frame, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thick, cv2.LINE_AA)


def parse_args():
    p = argparse.ArgumentParser(description="EAR + time-weighted closure ratio demo")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--model", type=str, default="face_landmarker.task")
    p.add_argument("--threshold", type=float, default=0.21)
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--window", type=float, default=10.0)
    p.add_argument("--ratio", type=float, default=0.35)
    return p.parse_args()


def main():
    args = parse_args()
    if not 0 < args.threshold < 0.8 or args.hold <= 0 or args.window <= 0 or not 0 < args.ratio < 1:
        raise SystemExit("Parameter ranges: 0<threshold<0.8, hold/window>0, 0<ratio<1")
    model = Path(args.model)
    if not model.exists():
        raise SystemExit(f"Model missing: {model}\nDownload this file: {MODEL_URL}")
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise SystemExit("Install packages: pip install -r requirements.txt") from exc

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera/video. Check camera access and index.")

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = TemporalDetector(args.threshold, args.hold, args.window, args.ratio)
    started = time.monotonic()
    last_ts_ms = -1
    calibration = []
    calibrate_start = None
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmark_detector:
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                now = time.monotonic()
                frame = cv2.flip(frame, 1)
                h,w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ms = max(int((now-started)*1000), last_ts_ms+1)
                last_ts_ms = ms
                output = landmark_detector.detect_for_video(mp_frame, ms)
                if output.face_landmarks:
                    lm = output.face_landmarks[0]
                    eyes = [landmarks_to_eye(lm, ix, w, h) for ix in (LEFT_EYE, RIGHT_EYE)]
                    ear = float(np.mean([eye_aspect_ratio(e) for e in eyes]))
                    state = detector.update(ear, now)
                    for eye in eyes:
                        coords = np.round(eye).astype(np.int32)
                        for x,y in coords:
                            cv2.circle(frame, (int(x),int(y)), 2, (10,220,245), -1)
                    color = (20,40,240) if state.warning else (50,210,120)
                    put(frame, f"EAR  {ear:.3f}  (limit {detector.threshold:.3f})", 20, 37)
                    pct = '--' if state.perclos_proxy is None else f"{state.perclos_proxy*100:4.1f}%"
                    put(frame, f"Closure ratio / {args.window:g}s: {pct}", 20, 74)
                    put(frame, f"Closed continuously: {state.closed_seconds:.1f}s", 20, 111)
                    put(frame, "ALERT: PROLONGED EYE CLOSURE" if state.warning else "Monitoring", 20, 158, color, 0.8)
                    if calibrate_start is not None:
                        calibration.append(ear)
                        remaining = max(0., 5-(now-calibrate_start))
                        put(frame, f"Keep eyes OPEN: {remaining:.1f}s", 20, 198, (0,225,255), 0.67)
                        if remaining <= 0:
                            # 개인화 시연: 정상 눈 뜬 EAR 중앙값의 70% (검증된 임계값 아님)
                            median = float(np.median(calibration))
                            detector.threshold = float(np.clip(0.7*median, 0.10, 0.35))
                            detector.reset()
                            calibrate_start = None
                            calibration.clear()
                else:
                    detector.reset()
                    calibrate_start = None
                    calibration.clear()
                    put(frame, "FACE NOT DETECTED", 20, 44, (30,30,240))
                put(frame, "q:quit  c:calibrate  +/-:threshold", 20, h-18, (235,235,235), 0.53, 1)
                cv2.imshow("Educational Drowsiness Demo", frame)
                key = cv2.waitKey(1) & 0xff
                if key == ord('q'): break
                if key == ord('c'):
                    calibrate_start = time.monotonic()
                    calibration.clear()
                    detector.reset()
                if key in (ord('+'), ord('=')):
                    detector.threshold = min(0.4, detector.threshold + 0.01)
                    detector.reset()
                if key in (ord('-'), ord('_')):
                    detector.threshold = max(0.08, detector.threshold - 0.01)
                    detector.reset()
        finally:
            cap.release()
            cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
