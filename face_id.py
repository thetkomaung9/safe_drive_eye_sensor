"""운전자 얼굴 식별: LBPH (Local Binary Patterns Histograms)
사람마다 얼굴이 다르므로, 등록된 얼굴 사진으로 '누가 운전 중인지' 알아낸다."""
from collections import Counter

import cv2
import numpy as np

FACE_SIZE = (100, 100)


def crop_face(gray, face):
    """전처리된 흑백 영상에서 얼굴만 잘라 100x100으로 맞춘다."""
    x, y, w, h = [int(v) for v in face]
    return cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)


def encode_png(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def decode_png(blob):
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)


class FaceIdentifier:
    def __init__(self, images, labels):
        """images: 얼굴 이미지 리스트, labels: 각 이미지의 driver_id"""
        self.enabled = len(images) > 0
        if self.enabled:
            # cv2.face 는 opencv-contrib-python 에 들어 있음
            self.model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
            self.model.train(images, np.array(labels, dtype=np.int32))

    def predict(self, face_img):
        """반환: (driver_id, distance)  distance가 작을수록 더 닮음"""
        label, distance = self.model.predict(face_img)
        return label, distance

    @staticmethod
    def vote(predictions, threshold, min_ratio=0.6):
        """여러 프레임의 결과를 모아 최종 결정. 반환: (driver_id 또는 None, 평균 distance)"""
        if not predictions:
            return None, None
        top, count = Counter(p[0] for p in predictions).most_common(1)[0]
        mean_dist = float(np.mean([d for l, d in predictions if l == top]))
        if count / len(predictions) >= min_ratio and mean_dist <= threshold:
            return top, mean_dist
        return None, mean_dist
