"""운전자 등록:  python enroll.py --name 딱코먼
1단계: 눈을 뜨고 카메라를 본다  -> 얼굴 사진 + 눈 뜬 상태 저장
2단계: 눈을 감는다               -> 눈 감긴 상태 저장
저장된 데이터로 main.py 가 '누가 운전 중인지' 식별하고, 그 사람에 맞는 기준으로 졸음을 판단한다."""
import argparse
import time

import cv2

import eye_state
import ear_state
from config import CLOSED_SECONDS, GRACE_SECONDS, OPEN_SAMPLES
import face_id
from camera import Camera
from database import EventDB
from detector import FaceEyeDetector

WINDOW = "Driver Enrollment"


def show(frame, lines, color=(255, 255, 255)):
    img = frame.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 14 + 28 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(1) & 0xFF


def wait_for_space(cam, lines):
    while True:
        frame = cam.read()
        if frame is None:
            raise RuntimeError("웹캠 영상을 읽을 수 없습니다.")
        key = show(frame, lines + ["Press SPACE to start (q = quit)"], (0, 255, 255))
        if key == 32:
            return True
        if key in (ord("q"), 27):
            return False


def collect_open(cam, det, ear=None, ears=None):
    """눈을 뜬 얼굴 샘플 수집: 얼굴과 눈이 모두 검출된 프레임만 사용"""
    samples, last, start = [], 0.0, time.time()
    while len(samples) < OPEN_SAMPLES and time.time() - start < 45:
        frame = cam.read()
        gray = det.preprocess(frame)
        face, eyes = det.detect(frame, gray)
        if ear is not None:
            value, _ = ear.measure(frame)
            if value is not None:
                ears.append(value)
        if face is not None and eyes and time.time() - last > 0.15:
            samples.append((gray, face, eyes)); last = time.time()
        show(frame, ["Step 1: Look at the camera, EYES OPEN", f"Collecting {len(samples)}/{OPEN_SAMPLES}"],
             (0, 255, 0))
    return samples


def collect_closed(cam, det, ear=None, ears=None):
    """눈을 감은 샘플 수집: 얼굴이 검출된 프레임을 사용"""
    samples, start = [], time.time()
    while time.time() - start < GRACE_SECONDS + CLOSED_SECONDS:
        frame = cam.read()
        gray = det.preprocess(frame)
        elapsed = time.time() - start
        if elapsed < GRACE_SECONDS:
            show(frame, ["Step 2: CLOSE your eyes now", "Keep them closed..."], (0, 165, 255))
            continue
        face, _ = det.detect(frame, gray)
        if ear is not None:
            value, _ = ear.measure(frame)
            if value is not None:
                ears.append(value)
        if face is not None:
            samples.append((gray, face))
        show(frame, ["Step 2: EYES CLOSED", f"{CLOSED_SECONDS - (elapsed - GRACE_SECONDS):.1f}s left"], (0, 0, 255))
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="운전자 이름")
    args = parser.parse_args()

    cam, det, db = Camera(), FaceEyeDetector(), EventDB()
    try:
        ear = ear_state.LandmarkEAR()
    except RuntimeError as exc:                 # mediapipe/모델이 없으면 EAR 없이 등록 (기존 방식만)
        print(f"[알림] EAR 측정을 건너뜁니다: {exc}")
        ear = None
    open_ears, closed_ears = [], []
    try:
        if not wait_for_space(cam, ["Step 1: Sit like you are driving.", "Keep your EYES OPEN."]):
            return
        open_samples = collect_open(cam, det, ear, open_ears)
        if len(open_samples) < 15:
            print("얼굴/눈이 충분히 검출되지 않았습니다. 조명을 밝게 하고 다시 시도하세요.")
            return
        if not wait_for_space(cam, ["Step 2: When you press SPACE,", "CLOSE your eyes for 3 seconds."]):
            return
        closed_samples = collect_closed(cam, det, ear, closed_ears)
        if len(closed_samples) < 10:
            print("눈 감은 얼굴이 충분히 검출되지 않았습니다. 다시 시도하세요.")
            return

        layout = eye_state.eye_layout_from_detections([(f, e) for _, f, e in open_samples])
        open_feats = [eye_state.compute_features(g, f, layout) for g, f, _ in open_samples]
        closed_feats = [eye_state.compute_features(g, f, layout) for g, f in closed_samples]
        result = eye_state.calibrate([x for x in open_feats if x], [x for x in closed_feats if x])

        driver_id = db.add_driver(args.name)
        db.add_face_samples(driver_id, [face_id.encode_png(face_id.crop_face(g, f)) for g, f, _ in open_samples])
        db.save_eye_profile(driver_id, layout, result["feature"], result["threshold"],
                            result["open_mean"], result["closed_mean"], result["quality"])

        if ear is not None and len(open_ears) >= 15 and len(closed_ears) >= 10:
            er = ear_state.calibrate_ear(open_ears, closed_ears)
            db.save_ear_profile(driver_id, er["threshold"], er["open_mean"], er["closed_mean"], er["quality"])
            from config import EAR_MIN_QUALITY
            eg = "GOOD" if er["quality"] >= 3.0 else "FAIR" if er["quality"] >= EAR_MIN_QUALITY else "POOR"
            print(f" - EAR 기준값: {er['threshold']:.3f}  (뜸 {er['open_mean']:.3f} / 감김 {er['closed_mean']:.3f})  "
                  f"d'={er['quality']:.2f} -> {eg}")
        elif ear is not None:
            print(" - EAR 샘플이 부족해 EAR 기준값은 저장하지 않았습니다 (얼굴이 안 잡힘?)")

        q = result["quality"]
        grade = "GOOD" if q >= 2.0 else "FAIR" if q >= eye_state.MIN_QUALITY else "POOR"
        print(f"등록 완료: {args.name} (id={driver_id})")
        print(f" - 얼굴 샘플 {len(open_samples)}장 저장")
        print(f" - 눈 측정 방법: {result['feature']}  기준값: {result['threshold']:.3f}  "
              f"(뜸 {result['open_mean']:.3f} / 감김 {result['closed_mean']:.3f})")
        print(f" - 눈 구분 품질 d'={q:.2f} -> {grade}")
        if grade == "POOR":
            print("   눈 뜸/감김 구분이 어렵습니다. 조명을 밝게 하고 다시 등록하세요."
                  " (그대로 쓰면 기본 방식으로 동작합니다)")
        frame = cam.read()
        show(frame, [f"Enrolled: {args.name}", f"Eye quality: {grade} (d'={q:.1f})"], (0, 255, 0))
        cv2.waitKey(2000)
    finally:
        if ear is not None:
            ear.close()
        cam.release(); cv2.destroyAllWindows(); db.close()


if __name__ == "__main__":
    main()
