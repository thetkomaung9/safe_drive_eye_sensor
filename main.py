"""실시간 운전자 졸음 감지 - 실행 파일  (종료: q 또는 ESC)"""
import argparse
import os
import time
from collections import deque

import cv2
import numpy as np
from camera import Camera
from detector import FaceEyeDetector
from drowsiness import DrowsinessJudge
from alarm import Alarm
from database import EventDB
import config
from config import (EAR_DEFAULT_THRESHOLD, EAR_MIN_QUALITY, EAR_SMOOTH, FACE_LOST_SEC, ASLEEP_SEC, ID_FRAMES, ID_THRESHOLD, ID_TIMEOUT, LIMIT_SEC, MIN_QUALITY,
                    PULL_OVER_SEC, REPEAT_EVENT_LIMIT, REPEAT_WINDOW_SEC, VEHICLE)
from eye_state import EyeOpenness
from ear_state import LandmarkEAR, EarOpenness, eye_box
from road_view import RoadView
from vehicle import Vehicle
from face_id import FaceIdentifier, crop_face, decode_png


# OpenCV putText 는 한글을 못 그려서 "?????"로 보인다 -> Pillow + 한글 글꼴이 있으면 그걸로 그린다
FONT_PATHS = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",              # macOS
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",                              # Windows
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",          # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
_font = None


def load_font(size=18):
    """한글 글꼴을 한 번만 불러온다. 없으면 None."""
    global _font
    if _font is None:
        _font = False
        try:
            from PIL import ImageFont
            for path in FONT_PATHS:
                if os.path.exists(path):
                    try:
                        _font = ImageFont.truetype(path, size)
                        break
                    except OSError:
                        continue
        except ImportError:
            pass
    return _font or None


def put_info(frame, text):
    """화면 아래쪽에 운전자 정보 표시 (한글 지원)"""
    font = None if text.isascii() else load_font()
    if font is None:
        cv2.putText(frame, text, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return
    from PIL import Image, ImageDraw
    h = frame.shape[0]
    strip = Image.fromarray(cv2.cvtColor(frame[h - 34:h], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(strip).text((10, 5), text, font=font, fill=(255, 255, 255))
    frame[h - 34:h] = cv2.cvtColor(np.array(strip), cv2.COLOR_RGB2BGR)


def draw(frame, face, eyes, drowsy, closed, fps, alert_level=None, eyes_open=True, info="", vehicle_text=""):
    color = (
        (0, 0, 255) if alert_level == "PULL_OVER"
        else (0, 165, 255) if alert_level == "WARNING"
        else (0, 200, 0)
    )
    if face is not None:
        x, y, w, h = face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 120, 0), 2)
    eye_color = color if alert_level or eyes_open else (0, 0, 255)   # 눈이 감기면 빨간 상자
    for (x, y, w, h) in eyes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), eye_color, 2)
    status = "DROWSY! WAKE UP" if drowsy else "OK"
    cv2.putText(frame, f"{status}  closed: {closed:.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if info:
        put_info(frame, info)
    if vehicle_text:
        cv2.putText(frame, vehicle_text, (120, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 170, 255), 2)   # FPS 줄 오른쪽 (상태 글자와 안 겹침)
    if alert_level == "WARNING":
        cv2.rectangle(frame, (0, 75), (frame.shape[1] - 1, 125), (0, 165, 255), -1)
        cv2.putText(frame, "WARNING: PLEASE STAY ALERT", (15, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    elif alert_level == "PULL_OVER":
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 6)
        cv2.rectangle(frame, (0, 75), (frame.shape[1] - 1, 145), (0, 0, 180), -1)
        cv2.putText(frame, "PULL OVER SAFELY AND REST", (15, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.putText(frame, "DROWSINESS DETECTED", (15, 137),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


def identify_driver(cam, detector, db, threshold):
    """얼굴을 여러 장 찍어 등록된 운전자 중 누구인지 찾는다. 반환: driver_id 또는 None"""
    blobs, labels = db.load_face_samples()
    if not blobs:
        print("등록된 운전자가 없습니다. 먼저 python enroll.py --name 이름 으로 등록하세요. (게스트 모드로 실행)")
        return None
    identifier = FaceIdentifier([decode_png(b) for b in blobs], labels)
    preds, t0 = [], time.time()
    while len(preds) < ID_FRAMES and time.time() - t0 < ID_TIMEOUT:
        frame = cam.read()
        if frame is None:
            break
        gray = detector.preprocess(frame)
        face, _ = detector.detect(frame, gray)
        if face is not None:
            preds.append(identifier.predict(crop_face(gray, face)))
        cv2.putText(frame, f"Identifying driver... {len(preds)}/{ID_FRAMES}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Driver Drowsiness Detection", frame)
        cv2.waitKey(1)
    driver_id, mean_dist = identifier.vote(preds, threshold)
    if driver_id is None:
        shown = f"{mean_dist:.0f}" if mean_dist is not None else "-"
        print(f"운전자를 식별하지 못했습니다 (거리 {shown}, 기준 {threshold:.0f}). 게스트 모드로 실행합니다.")
    else:
        print(f"운전자 식별: {db.get_driver_name(driver_id)} (거리 {mean_dist:.0f})")
    return driver_id


def main():
    parser = argparse.ArgumentParser(description="실시간 운전자 졸음 감지")
    parser.add_argument("--driver", help="이름으로 운전자 직접 선택 (얼굴 식별 건너뜀)")
    parser.add_argument("--guest", action="store_true", help="등록 없이 기본 방식으로 실행")
    parser.add_argument("--method", choices=["auto", "ear", "personal", "haar"], default="auto",
                        help="눈 판단 방법 (auto: EAR 우선 -> 개인 Sobel -> Haar)")
    parser.add_argument("--no-sim", action="store_true", help="차량 시뮬레이션 창 끄기")
    parser.add_argument("--id-threshold", type=float, default=ID_THRESHOLD, help="얼굴 식별 거리 기준")
    args = parser.parse_args()
    config.validate()

    cam, detector, db = Camera(), FaceEyeDetector(), EventDB()
    judge, alarm = DrowsinessJudge(LIMIT_SEC, PULL_OVER_SEC, REPEAT_EVENT_LIMIT), Alarm()
    session_id = None
    was_drowsy, episode_max, episode_alert = False, 0.0, None
    try:
        # 1) 운전자 식별 -> 2) 그 사람의 눈 보정값 불러오기
        driver_id, driver_name, openness, ear_det, ear_open = None, "Guest", None, None, None
        display_name = driver_name
        if args.driver:
            driver_id = db.find_driver(args.driver)
            if driver_id is None:
                print(f"'{args.driver}' 이름의 운전자가 없습니다.")
                return
        elif not args.guest:
            driver_id = identify_driver(cam, detector, db, args.id_threshold)
        if driver_id is not None:
            driver_name = db.get_driver_name(driver_id)
            if not driver_name.isascii() and load_font() is None:   # 한글 글꼴이 없으면 화면엔 번호로 표시
                display_name = f"Driver #{driver_id}"
            else:
                display_name = driver_name
            profile = db.get_eye_profile(driver_id)
            if args.method in ("auto", "personal") and profile and profile["quality"] >= MIN_QUALITY:
                openness = EyeOpenness(profile["layout"], profile["feature"], profile["threshold"])
            elif args.method in ("auto", "personal"):
                print("눈 보정 품질이 낮아 기본 방식(Haar)으로 눈을 판단합니다. 다시 등록해 보세요.")
        if args.method in ("auto", "ear"):                    # EAR (Face Landmarker): 가장 우선
            try:
                ear_det = LandmarkEAR()
                ep = db.get_ear_profile(driver_id) if driver_id is not None else None
                if ep and ep["quality"] >= EAR_MIN_QUALITY:
                    ear_thr = ep["threshold"]
                else:
                    ear_thr = EAR_DEFAULT_THRESHOLD
                    print(f"EAR 개인 기준이 없어 기본값 {ear_thr} 를 씁니다 (교육용, 안전 기준 아님).")
                ear_open = EarOpenness(ear_thr, EAR_SMOOTH)
                openness = None
            except RuntimeError as exc:
                print(f"[EAR 사용 불가 -> 다른 방식으로 동작] {exc}")
                ear_det = None

        session_id = db.start_session(driver_id)
        vehicle, view, last_state = Vehicle(**VEHICLE), RoadView(), "CRUISE"
        drowsy_events = deque()
        prev = time.time()
        while True:
            frame = cam.read()
            if frame is None:
                break
            gray = detector.preprocess(frame)
            if ear_det is not None:                           # EAR 방식: 얼굴 없음(None)은 '눈 감김'이 아님
                ear_val, eye_pts = ear_det.measure(frame)
                face, eyes = (True if ear_val is not None else None), [eye_box(p) for p in eye_pts]
                if ear_val is None:
                    ear_open.reset()
                    eyes_open, info = True, f"{display_name} | FACE LOST"
                else:
                    eyes_open, smooth = ear_open.update(ear_val)
                    info = f"{display_name} | EAR {smooth:.3f} / thr {ear_open.threshold:.3f}"
            else:
                face, eyes = detector.detect(frame, gray)
                if openness is not None and face is not None:     # 이 운전자에 맞춘 Sobel 방식
                    eyes_open, score, eyes = openness.update(gray, face)
                    info = f"{display_name} | eye {score:.2f} / thr {openness.threshold:.2f}"
                else:                                             # 기본 방식(Haar): 눈이 검출되면 뜬 것
                    if openness is not None:
                        openness.reset()
                    eyes_open = len(eyes) > 0
                    info = f"{display_name} | basic mode"
            drowsy, closed = judge.update(face is not None, eyes_open)
            face_lost = judge.face_lost_seconds >= FACE_LOST_SEC
            t = time.time(); dt = t - prev; fps = 1 / max(dt, 1e-6); prev = t

            if drowsy:
                while drowsy_events and t - drowsy_events[0] > REPEAT_WINDOW_SEC:
                    drowsy_events.popleft()
                repeated_events = len(drowsy_events) + (0 if was_drowsy else 1)
                alert_level = judge.alert_level(drowsy, closed, repeated_events)
                alarm.alert(alert_level)
                episode_max = max(episode_max, closed)
                episode_alert = (
                    "PULL_OVER"
                    if alert_level == "PULL_OVER" or episode_alert == "PULL_OVER"
                    else "WARNING"
                )
            elif was_drowsy:                                # 졸음 상태가 끝남 -> DB에 기록
                db.log_event(session_id, "DROWSY", episode_max, episode_alert)
                drowsy_events.append(t)
                episode_max, episode_alert = 0.0, None
            was_drowsy = drowsy

            # 잠듦(눈 감김이 ASLEEP_SEC 이상) -> 비상등 + 갓길 자동 정차 시작
            if drowsy and closed >= ASLEEP_SEC and vehicle.trigger_emergency():
                db.log_event(session_id, "AUTO_PULL_OVER", closed, "PULL_OVER")
            vehicle.update(dt)
            if vehicle.state == Vehicle.STOPPED and last_state != Vehicle.STOPPED:
                db.log_event(session_id, "VEHICLE_STOPPED", 0.0)
            last_state = vehicle.state

            draw(frame, face if ear_det is None else None, eyes, drowsy, closed, fps, episode_alert if drowsy else None,
                 eyes_open, info, "" if vehicle.state == Vehicle.CRUISE else f"CAR: {vehicle.state}")
            if face_lost:                                   # 경고만: 자동 정차(졸음 확정)로 이어지지 않음
                cv2.putText(frame, f"FACE LOST {judge.face_lost_seconds:.0f}s - LOOK AT ROAD/CAMERA", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
            cv2.imshow("Driver Drowsiness Detection", frame)
            if not args.no_sim:
                cv2.imshow("Vehicle Simulation", view.render(vehicle))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c") and vehicle.cancel():        # 운전자가 직접 핸들/브레이크를 잡음
                db.log_event(session_id, "DRIVER_TAKEOVER", 0.0)
            elif key == ord("r"):
                vehicle.reset(); last_state = vehicle.state
    finally:
        if was_drowsy and session_id is not None:
            db.log_event(session_id, "DROWSY", episode_max, episode_alert)
        if ear_det is not None:
            ear_det.close()
        cam.release()
        cv2.destroyAllWindows()
        if session_id is not None:
            db.end_session(session_id)
        db.close()


if __name__ == "__main__":
    main()