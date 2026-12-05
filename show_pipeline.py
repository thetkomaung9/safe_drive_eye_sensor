"""영상처리 단계 시각화 (발표 / 보고서용 그림 만들기)
  python show_pipeline.py                    # 웹캠 실시간 (s = 그림 저장, q = 종료)
  python show_pipeline.py --image 사진.jpg    # 사진 한 장 처리해서 pipeline_demo.png 저장
눈 상태를 판단하기까지 거치는 영상처리 9단계를 한 장에 보여 준다."""
import argparse

import cv2
import numpy as np

import eye_state
import face_id
from camera import Camera
from detector import FaceEyeDetector

TILE_W, TILE_H, BAR = 320, 240, 26


def lbp_image(gray):
    """Local Binary Pattern: 각 픽셀을 이웃 8개와 비교해 0/1 -> 8비트 숫자로 바꾼다 (얼굴 식별에 쓰는 질감 특징)"""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    code = np.zeros(center.shape, np.uint8)
    for bit, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        neighbor = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        code |= (neighbor >= center).astype(np.uint8) << bit
    return code


def tile(img, caption):
    """이미지를 320x240 칸에 맞추고 위에 설명 글자를 붙인다"""
    if img is None:
        img = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        cv2.putText(img, "no face found", (80, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = min(TILE_W / w, (TILE_H - BAR) / h)
    img = cv2.resize(img, (max(int(w * scale), 1), max(int(h * scale), 1)), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    y0, x0 = BAR + (TILE_H - BAR - img.shape[0]) // 2, (TILE_W - img.shape[1]) // 2
    canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    cv2.rectangle(canvas, (0, 0), (TILE_W, BAR), (60, 40, 20), -1)
    cv2.putText(canvas, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return canvas


def build_montage(frame, det, layout=None):
    layout = layout or eye_state.DEFAULT_LAYOUT
    gray_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray_raw)
    blurred = cv2.GaussianBlur(equalized, (3, 3), 0)
    gray = det.preprocess(frame)                       # 실제 프로그램이 쓰는 전처리와 같다
    face, _ = det.detect(frame, gray)

    detected, eye_crop, sobel, dark, lbp = frame.copy(), None, None, None, None
    if face is not None:
        x, y, w, h = [int(v) for v in face]
        cv2.rectangle(detected, (x, y), (x + w, y + h), (255, 120, 0), 2)
        boxes = eye_state.eye_boxes(face, layout)
        for (ex, ey, ew, eh) in boxes:
            cv2.rectangle(detected, (ex, ey), (ex + ew, ey + eh), (0, 200, 0), 2)
        detected = detected[max(y - 20, 0):y + h + 20, max(x - 20, 0):x + w + 20]
        crops = [cv2.resize(gray[max(ey, 0):ey + eh, max(ex, 0):ex + ew], (96, 48)) for ex, ey, ew, eh in boxes]
        eye_crop = np.hstack(crops)                                              # 두 눈 영역 (확대)
        sobel = cv2.convertScaleAbs(cv2.Sobel(eye_crop, cv2.CV_32F, 0, 1, ksize=3))
        sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)              # 세로 방향 경계(눈꺼풀/홍채)
        face_img = cv2.resize(gray[y:y + h, x:x + w], (100, 100))
        dark = ((eye_crop < np.percentile(face_img, 15)) * 255).astype(np.uint8)  # 어두운 픽셀 이진화
        lbp = lbp_image(face_id.crop_face(gray, face))

    tiles = [tile(frame, "1 Original (color)"), tile(gray_raw, "2 Grayscale"),
             tile(equalized, "3 Histogram equalization"), tile(blurred, "4 Gaussian blur (denoise)"),
             tile(detected if face is not None else None, "5 Haar face + eye regions"),
             tile(eye_crop, "6 Eye regions (zoom)"), tile(sobel, "7 Sobel edges (eyelid/iris)"),
             tile(dark, "8 Dark-pixel threshold"), tile(lbp, "9 LBP texture (face ID)")]
    return np.vstack([np.hstack(tiles[i:i + 3]) for i in (0, 3, 6)])


def main():
    parser = argparse.ArgumentParser(description="영상처리 단계 시각화")
    parser.add_argument("--image", help="사진 파일 (없으면 웹캠 사용)")
    parser.add_argument("--out", default="pipeline_demo.png", help="저장할 그림 파일")
    args = parser.parse_args()
    det = FaceEyeDetector()
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"사진을 읽을 수 없습니다: {args.image}")
        cv2.imwrite(args.out, build_montage(frame, det))
        print(f"저장됨: {args.out}")
        return
    cam = Camera()
    try:
        while True:
            frame = cam.read()
            if frame is None:
                break
            montage = build_montage(frame, det)
            cv2.imshow("Image Processing Pipeline  (s = save, q = quit)", montage)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                cv2.imwrite(args.out, montage)
                print(f"저장됨: {args.out}")
            elif key in (ord("q"), 27):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
