"""웹캠에서 영상을 한 장(frame)씩 읽는 클래스"""
import cv2


class Camera:
    def __init__(self, index=0, width=640, height=480, mirror=True):
        self.mirror = mirror   # 거울처럼 좌우 반전 (등록할 때와 운전할 때 같은 방향이어야 함)
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError("웹캠을 열 수 없습니다. 카메라 번호(index)를 확인하세요.")

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        return cv2.flip(frame, 1) if self.mirror else frame

    def release(self):
        self.cap.release()
