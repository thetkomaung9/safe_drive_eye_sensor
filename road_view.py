"""도로 시뮬레이션 화면 (위에서 내려다보는 그림)"""
import cv2
import numpy as np

STATE_TEXT = {"CRUISE": "DRIVING", "SIGNALING": "HAZARD ON - WARNING OTHERS",
              "PULLING_OVER": "PULLING OVER TO SHOULDER", "STOPPED": "STOPPED SAFELY"}
STATE_COLOR = {"CRUISE": (0, 200, 0), "SIGNALING": (0, 170, 255), "PULLING_OVER": (0, 100, 255), "STOPPED": (0, 0, 255)}


class RoadView:
    def __init__(self, width=420, height=640, scale=30.0):
        self.w, self.h, self.scale = width, height, scale     # scale: 1m = 30px
        self.car_sy = int(height * 0.72)                      # 자동차가 화면에서 놓이는 높이

    def sx(self, x):
        return int((x + 6.0) * self.scale)

    def render(self, car):
        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[:] = (60, 130, 60)                                                         # 풀밭
        cv2.rectangle(img, (self.sx(-3.5), 0), (self.sx(3.5), self.h), (70, 70, 70), -1)   # 도로
        cv2.rectangle(img, (self.sx(3.5), 0), (self.sx(6.0), self.h), (100, 100, 100), -1)  # 갓길
        for x in (-3.5, 3.5):
            cv2.line(img, (self.sx(x), 0), (self.sx(x), self.h), (240, 240, 240), 2)
        period = 9.0                                                                   # 차선 점선 (바닥이 뒤로 흐름)
        base = int(car.y // period)
        for k in range(-3, int(self.h / self.scale / period) + 4):
            wy = (base + k) * period
            y1 = int(self.car_sy - (wy - car.y) * self.scale)
            cv2.line(img, (self.sx(0), y1), (self.sx(0), y1 - int(3.0 * self.scale)), (240, 240, 240), 2)
        self._car(img, car)
        color = STATE_COLOR[car.state]
        cv2.rectangle(img, (0, 0), (self.w, 74), (0, 0, 0), -1)
        cv2.putText(img, STATE_TEXT[car.state], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, f"{car.speed * 3.6:5.1f} km/h   dist {car.y:6.0f} m", (10, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(img, "c: driver takeover   r: reset", (10, self.h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        return img

    def _car(self, img, car):
        cx, cy = self.sx(car.x), self.car_sy
        hw, hh = int(0.9 * self.scale), int(2.25 * self.scale)
        cv2.rectangle(img, (cx - hw, cy - hh), (cx + hw, cy + hh), (200, 120, 40), -1)          # 차체
        cv2.rectangle(img, (cx - hw + 5, cy - hh + 18), (cx + hw - 5, cy - hh + 44), (50, 30, 20), -1)  # 앞유리
        if car.braking:                                                                          # 브레이크등
            for dx in (-hw + 4, hw - 12):
                cv2.rectangle(img, (cx + dx, cy + hh - 6), (cx + dx + 8, cy + hh), (0, 0, 255), -1)
        if car.hazard and int(car.t_total * 3) % 2 == 0:                                       # 비상등 깜빡임
            for dx, dy in ((-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)):
                cv2.circle(img, (cx + dx, cy + dy), 11, (0, 170, 255), 2)
                cv2.circle(img, (cx + dx, cy + dy), 6, (0, 200, 255), -1)
