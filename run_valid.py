"""실제 웹캠 검증 프로그램 (조명 / 안경 조건별 성능 측정)

  python run_valid.py --driver 딱코먼 --lighting normal --glasses no   # 1회 측정 (약 1분)
  python run_valid.py --report                                          # 결과 표 만들기

측정 방법: 화면 지시에 따라 '눈 뜸' / '눈 감김'을 번갈아 한다. 지시가 곧 정답(ground truth)이다.
같은 영상으로 세 방법을 동시에 비교한다.
  - basic   : Haar 눈 검출만 사용 (기본 방식)
  - personal: 등록된 운전자 맞춤 Sobel/어두운 픽셀 기준 (enroll.py 로 등록 필요)
  - ear     : Face Landmarker 눈 랜드마크 EAR (mediapipe + face_landmarker.task 필요, 개인 기준 있으면 사용)
지표: Precision / Recall / F1 / 정확도 / 오경보 횟수 / 경고 성공률 / 경고까지 걸린 시간 / 얼굴 식별률 / FPS
(양성 = 눈 감김. 수업 원칙: 얼굴/눈을 못 찾은 프레임은 '감김'이 아니라 '미검출(lost)'로 따로 센다 -> 한계 분석 자료)"""
import argparse
import csv
import os
import platform
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

from camera import Camera
from database import EventDB
from detector import FaceEyeDetector
from drowsiness import DrowsinessJudge
from eye_state import EyeOpenness
from ear_state import LandmarkEAR, EarOpenness
from face_id import FaceIdentifier, crop_face, decode_png
from config import EAR_DEFAULT_THRESHOLD, EAR_MIN_QUALITY, EAR_SMOOTH, LIMIT_SEC, PULL_OVER_SEC, REPEAT_EVENT_LIMIT
from config import VALID_GRACE_SEC as GRACE_SEC, VALID_REST_SEC as REST_SEC

CSV_DEFAULT = "validation_results.csv"
WINDOW = "Validation"
METHOD_NAMES = {"basic": "기본(Haar)", "personal": "개인맞춤(Sobel)", "ear": "EAR(랜드마크)"}
FIELDS = ["time", "driver", "lighting", "glasses", "method", "brightness", "frames_open", "frames_closed",
          "tp", "fp", "tn", "fn", "lost", "false_alarms", "reps_total", "reps_hit", "mean_delay", "id_total",
          "id_ok", "id_dist", "d_prime", "fps", "env"]


def environment(cam):
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
        ram = f"{ram:.0f}GB"
    except (ValueError, OSError, AttributeError):
        ram = "-"
    w, h = int(cam.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cam.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return (f"OS {platform.system()} {platform.release()} | CPU {platform.processor() or platform.machine()}"
            f" x{os.cpu_count()} | RAM {ram} | Python {platform.python_version()} | OpenCV {cv2.__version__}"
            f" | Webcam {w}x{h}")


def metrics(tp, fp, tn, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else 0.0
    return precision, recall, f1, acc


def wait_space(cam, lines):
    while True:
        frame = cam.read()
        if frame is None:
            raise RuntimeError("웹캠 영상을 읽을 수 없습니다.")
        overlay(frame, lines + ["SPACE = start, q = quit"], (0, 255, 255))
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            return
        if key in (ord("q"), 27):
            raise KeyboardInterrupt


def overlay(frame, lines, color):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 14 + 28 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow(WINDOW, frame)


def cue_sound(truth):
    """눈 감기/뜨기 지시 소리. 눈을 감으면 화면 글자를 볼 수 없으므로 소리가 필수.
    macOS: 시스템 효과음(감기=낮은 Basso, 뜨기=맑은 Glass) + 음성(close / open). 그 외: 터미널 벨."""
    import subprocess
    if sys.platform == "darwin":
        sound = "/System/Library/Sounds/" + ("Basso.aiff" if truth == "closed" else "Glass.aiff")
        word = "close" if truth == "closed" else "open"
        try:
            subprocess.Popen(f'afplay "{sound}"; say -r 220 {word}', shell=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
    print("\a" if truth == "closed" else "\a\a", end="", flush=True)


def method_names(openness, ear_det):
    return ["basic"] + (["personal"] if openness else []) + (["ear"] if ear_det is not None else [])


def run_segment(cam, det, truth, seconds, openness, identifier, driver_id, st, label, ear_det=None, ear_open=None):
    """한 구간(눈 뜸 또는 눈 감김)을 측정해서 통계 st 에 더한다."""
    names = method_names(openness, ear_det)
    judges = {n: DrowsinessJudge(LIMIT_SEC, PULL_OVER_SEC, REPEAT_EVENT_LIMIT) for n in names}
    if openness:
        openness.reset()
    if ear_open:
        ear_open.reset()
    prev = {n: False for n in names}
    hit = {n: None for n in names}
    t0 = time.time()
    cue_sound(truth)          # 눈을 감고 있으면 화면이 안 보이므로 '소리'로 지시한다
    while True:
        frame = cam.read()
        if frame is None:
            raise RuntimeError("웹캠 영상을 읽을 수 없습니다.")
        now = time.time(); el = now - t0
        if el >= GRACE_SEC + seconds:
            break
        gray = det.preprocess(frame)
        face, eyes = det.detect(frame, gray)
        eyes_open = {"basic": len(eyes) > 0}
        found = {n: face is not None for n in names}
        if openness:
            eyes_open["personal"] = openness.update(gray, face)[0] if face is not None else False
            if face is None:
                openness.reset()
        if ear_det is not None:
            ear_val, _ = ear_det.measure(frame)
            found["ear"] = ear_val is not None
            if ear_val is None:
                ear_open.reset(); eyes_open["ear"] = True
            else:
                eyes_open["ear"] = ear_open.update(ear_val)[0]
        scoring = el >= GRACE_SEC
        if scoring:                                            # 진단용 기록: 어디서 틀리는지 보려고
            st["trace"].append((label, truth, round(el - GRACE_SEC, 2),
                                round(ear_val, 3) if ear_det is not None and ear_val is not None else "",
                                *[(0 if not found[n] else 2 if eyes_open[n] else 1) for n in names]))
        if face is not None:
            fx, fy, fw, fh = [int(v) for v in face]
            raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[fy:fy + fh, fx:fx + fw]
            if scoring:
                st["brightness"].append(float(raw.mean()))
            if scoring and truth == "open" and identifier is not None:
                label_id, dist = identifier.predict(crop_face(gray, face))
                st["id_total"] += 1; st["id_ok"] += int(label_id == driver_id); st["id_dist"].append(dist)
        st["frames"] += 1
        for n in names:
            drowsy, _ = judges[n].update(found[n], eyes_open[n], now)
            pred_closed = not eyes_open[n]
            m = st[n]
            if scoring:
                if not found[n]:                              # 미검출은 '감김'이 아님 -> 따로 센다
                    m["lost"] += 1
                elif truth == "closed":
                    m["tp" if pred_closed else "fn"] += 1
                else:
                    m["fp" if pred_closed else "tn"] += 1
                    if drowsy and not prev[n]:
                        m["false_alarms"] += 1
            if truth == "closed" and drowsy and hit[n] is None:
                hit[n] = el
            prev[n] = drowsy
        # 화면 표시
        shown = frame.copy()
        if face is not None:
            x, y, w, h = [int(v) for v in face]
            cv2.rectangle(shown, (x, y), (x + w, y + h), (255, 120, 0), 2)
        left = max(GRACE_SEC + seconds - el, 0)
        cue = "CLOSE YOUR EYES!" if truth == "closed" else "OPEN YOUR EYES WIDE! (blink normally)"
        color = (0, 0, 255) if truth == "closed" else (0, 200, 0)
        state = " | ".join(f"{n}:{'LOST' if not found[n] else 'CLOSED' if not eyes_open[n] else 'open'}" for n in names)
        overlay(shown, [f"{label}  {cue}", f"{left:.1f}s left" + ("  (get ready)" if not scoring else ""), state], color)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt
    if truth == "closed":
        for n in names:
            st[n]["reps_total"] += 1
            if hit[n] is not None:
                st[n]["reps_hit"] += 1; st[n]["delays"].append(hit[n])


def new_stats(names):
    st = {"trace": [], "brightness": [], "frames": 0, "id_total": 0, "id_ok": 0, "id_dist": []}
    for n in names:
        st[n] = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "lost": 0, "false_alarms": 0, "reps_total": 0, "reps_hit": 0, "delays": []}
    return st


def diagnose(st, names):
    """측정 직후 원인 분석용 요약: 눈 뜸/감김 구간의 EAR 분포, 구간 시작 후 시간별 오답률"""
    tr = st["trace"]
    with open("validation_trace.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment", "truth", "sec_in_segment", "ear"] + [f"{n}(2=open,1=closed,0=lost)" for n in names])
        w.writerows(tr)
    for truth in ("open", "closed"):
        e = [r[3] for r in tr if r[1] == truth and r[3] != ""]
        if e:
            q = np.percentile(e, [5, 50, 95])
            print(f"[진단] 정답={truth:6s} EAR 5%/중앙/95% = {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}  (프레임 {len(e)})")
    for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 99)):
        rows = [r for r in tr if lo <= r[2] < hi and r[3] != ""]
        if rows:
            wrong = sum(1 for r in rows if (r[1] == "closed") != (r[3] < 0.134))
            print(f"[진단] 구간 시작 후 {lo}~{hi if hi < 99 else '끝'}초: EAR 0.134 기준 오답 {wrong}/{len(rows)}")
    lost = sum(1 for r in tr if r[3] == "")
    print(f"[진단] 얼굴 미검출 프레임 {lost}/{len(tr)}  (자세한 값: validation_trace.csv)")


def run_validation(args):
    cam, det, db = Camera(), FaceEyeDetector(), EventDB()
    openness = identifier = driver_id = ear_det = ear_open = None
    d_prime = ear_q = ""
    try:
        if args.driver:
            driver_id = db.find_driver(args.driver)
            profile = db.get_eye_profile(driver_id) if driver_id else None
            if profile is None:
                print(f"'{args.driver}' 운전자가 등록돼 있지 않아 기본(Haar) 방식만 측정합니다.")
            else:
                openness = EyeOpenness(profile["layout"], profile["feature"], profile["threshold"])
                d_prime = round(profile["quality"], 2)
                blobs, labels = db.load_face_samples()
                identifier = FaceIdentifier([decode_png(b) for b in blobs], labels)
        try:                                                   # EAR: 모델/mediapipe 가 있으면 함께 측정
            ear_det = LandmarkEAR()
            ep = db.get_ear_profile(driver_id) if driver_id else None
            usable = bool(ep and ep["quality"] >= EAR_MIN_QUALITY)
            ear_open = EarOpenness(ep["threshold"] if usable else EAR_DEFAULT_THRESHOLD, EAR_SMOOTH)
            ear_q = round(ep["quality"], 2) if ep else ""
            if not usable:
                print(f"EAR 개인 기준이 없어 기본값 {EAR_DEFAULT_THRESHOLD} 로 측정합니다.")
        except RuntimeError as exc:
            print(f"EAR 방식은 건너뜁니다: {exc}")
        names = method_names(openness, ear_det)
        id_name = "personal" if openness else None
        st = new_stats(names)
        plan = [("open", args.open_seconds, "[1] OPEN")]
        for i in range(args.reps):
            plan += [("closed", args.closed_seconds, f"[{i + 1}/{args.reps}] CLOSED"), ("open", REST_SEC, f"[{i + 1}/{args.reps}] OPEN")]
        total = sum(GRACE_SEC + s for _, s, _ in plan)
        print(f"조건: 조명={args.lighting}, 안경={args.glasses} | 예상 소요 약 {total:.0f}초")
        wait_space(cam, [f"Lighting: {args.lighting}  Glasses: {args.glasses}",
                         "Follow the on-screen cue. Eyes OPEN / CLOSED."])
        t_start = time.time()
        for truth, seconds, label in plan:
            run_segment(cam, det, truth, seconds, openness, identifier, driver_id, st, label, ear_det, ear_open)
        fps = st["frames"] / max(time.time() - t_start, 1e-6)
        env = environment(cam)
    except KeyboardInterrupt:
        print("중단했습니다. 이번 측정은 저장하지 않습니다.")
        return
    finally:
        if ear_det is not None:
            ear_det.close()
        cam.release(); cv2.destroyAllWindows(); db.close()

    diagnose(st, names)
    if os.path.exists(args.csv) and open(args.csv, encoding="utf-8").readline().strip().split(",") != FIELDS:
        print(f"{args.csv} 는 이전 형식입니다(열이 다름). 파일 이름을 바꿔 두고(예: validation_old.csv) 다시 측정하세요.")
        return
    new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n in names:
            m = st[n]
            p, r, f1, acc = metrics(m["tp"], m["fp"], m["tn"], m["fn"])
            row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "driver": args.driver or "Guest",
                   "lighting": args.lighting, "glasses": args.glasses, "method": n,
                   "brightness": round(float(np.mean(st["brightness"])), 1) if st["brightness"] else "",
                   "frames_open": m["tn"] + m["fp"], "frames_closed": m["tp"] + m["fn"],
                   "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"], "lost": m["lost"], "false_alarms": m["false_alarms"],
                   "reps_total": m["reps_total"], "reps_hit": m["reps_hit"],
                   "mean_delay": round(float(np.mean(m["delays"])), 2) if m["delays"] else "",
                   "id_total": st["id_total"] if n == id_name else 0, "id_ok": st["id_ok"] if n == id_name else 0,
                   "id_dist": round(float(np.mean(st["id_dist"])), 1) if st["id_dist"] and n == id_name else "",
                   "d_prime": d_prime if n == "personal" else ear_q if n == "ear" else "", "fps": round(fps, 1), "env": env}
            w.writerow(row)
            print(f"[{METHOD_NAMES[n]}] P={p:.2f} R={r:.2f} F1={f1:.2f} 정확도={acc:.2f} "
                  f"오경보={m['false_alarms']} 경고성공={m['reps_hit']}/{m['reps_total']}")
    print(f"저장됨: {args.csv}   (전체 표 보기: python run_valid.py --report)")


def report(csv_path, out_path="validation_report.md"):
    if not os.path.exists(csv_path):
        print(f"{csv_path} 파일이 없습니다. 먼저 측정을 실행하세요.")
        return
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["lighting"], r["glasses"], r["method"])].append(r)

    def summarize(rs):
        s = {k: sum(int(r[k] or 0) for r in rs) for k in ("tp", "fp", "tn", "fn", "false_alarms", "reps_total",
                                                         "reps_hit", "id_total", "id_ok", "lost")}
        p, rc, f1, acc = metrics(s["tp"], s["fp"], s["tn"], s["fn"])
        dl = [(float(r["mean_delay"]), int(r["reps_hit"])) for r in rs if r["mean_delay"] not in ("", None) and int(r["reps_hit"])]
        delay = sum(d * n for d, n in dl) / sum(n for _, n in dl) if dl else None
        br = [float(r["brightness"]) for r in rs if r["brightness"]]
        return {"p": p, "r": rc, "f1": f1, "acc": acc, "fa": s["false_alarms"], "hit": f"{s['reps_hit']}/{s['reps_total']}",
                "delay": f"{delay:.2f}" if delay is not None else "-", "bright": f"{np.mean(br):.0f}" if br else "-",
                "id": f"{s['id_ok'] / s['id_total'] * 100:.0f}%" if s["id_total"] else "-", "runs": len(rs),
                "lost": f"{s['lost'] / max(s['lost'] + s['tp'] + s['fp'] + s['tn'] + s['fn'], 1) * 100:.1f}%"}

    head = ("| 조명 | 안경 | 방법 | 얼굴 밝기 | Precision | Recall | F1 | 정확도 | 오경보(횟수) | 경고 성공 | 경고 지연(초) | 얼굴 식별 | 미검출 프레임 | 측정 횟수 |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = []
    for (light, gl, method), rs in sorted(groups.items()):
        x = summarize(rs)
        lines.append(f"| {light} | {gl} | {METHOD_NAMES.get(method, method)} | {x['bright']} | {x['p']:.2f} | {x['r']:.2f} | "
                     f"{x['f1']:.2f} | {x['acc']:.2f} | {x['fa']} | {x['hit']} | {x['delay']} | {x['id']} | {x['lost']} | {x['runs']} |")
    for method in ("basic", "personal", "ear"):
        rs = [r for r in rows if r["method"] == method]
        if rs:
            x = summarize(rs)
            lines.append(f"| **전체** | - | **{METHOD_NAMES[method]}** | {x['bright']} | {x['p']:.2f} | {x['r']:.2f} | {x['f1']:.2f} | "
                         f"{x['acc']:.2f} | {x['fa']} | {x['hit']} | {x['delay']} | {x['id']} | {x['lost']} | {x['runs']} |")
    text = ("# 졸음 감지 검증 결과\n\n- 양성 = 눈 감김. Precision = TP/(TP+FP), Recall = TP/(TP+FN), "
            "F1 = 2PR/(P+R)\n- 미검출 프레임 = 얼굴/랜드마크를 못 찾은 비율 (눈 감김으로 세지 않고 별도 집계)\n- 경고 지연 = '눈 감으세요' 지시 후 졸음 경고가 울릴 때까지 걸린 시간 (사람 반응 시간 포함)\n\n"
            + head + "\n" + "\n".join(lines) + f"\n\n## 검증 환경\n{rows[-1]['env']}\n")
    print(text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"저장됨: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="실제 웹캠 검증")
    ap.add_argument("--driver", help="등록된 운전자 이름 (없으면 기본 방식만 측정)")
    ap.add_argument("--lighting", default="normal", help="조명 조건 이름 (예: bright, normal, dim, backlight)")
    ap.add_argument("--glasses", default="no", choices=["yes", "no"], help="안경 착용 여부")
    ap.add_argument("--reps", type=int, default=5, help="눈 감기 반복 횟수")
    ap.add_argument("--open-seconds", type=float, default=15.0, help="처음 눈 뜨고 있는 시간(초)")
    ap.add_argument("--closed-seconds", type=float, default=3.0, help="눈 감고 있는 시간(초)")
    ap.add_argument("--csv", default=CSV_DEFAULT)
    ap.add_argument("--report", action="store_true", help="저장된 결과로 표 만들기")
    args = ap.parse_args()
    report(args.csv) if args.report else run_validation(args)


if __name__ == "__main__":
    main()
