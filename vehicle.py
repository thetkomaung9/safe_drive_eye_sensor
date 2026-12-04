"""차량 모델 (시뮬레이션)
운전자가 '잠든 상태'가 되면: 비상등 켜기 -> 갓길로 이동하며 감속 -> 갓길에 정차 (비상등 유지).
※ 실제 차량을 제어하는 코드가 아니다. trigger_emergency / cancel / update 인터페이스는
   나중에 Arduino 장난감 차 같은 하드웨어 클래스로 바꿔 끼울 수 있게 만들었다."""


class Vehicle:
    CRUISE, SIGNALING, PULLING_OVER, STOPPED = "CRUISE", "SIGNALING", "PULLING_OVER", "STOPPED"
    LANE_X = -1.75      # 현재 주행 차로 중앙 (m)  (도로: -3.5 ~ 3.5, 갓길: 3.5 ~ 6.0)
    SHOULDER_X = 4.75   # 갓길 중앙 (m)

    def __init__(self, cruise_speed=22.0, signal_sec=3.0, decel=2.5, lateral_speed=1.0, creep_speed=3.0):
        self.cruise_speed = cruise_speed    # 22 m/s = 약 80 km/h
        self.signal_sec = signal_sec        # 비상등만 켜고 주변에 알리는 시간
        self.decel = decel                  # 감속도 (m/s^2), 급제동이 아닌 편안한 감속
        self.lateral_speed = lateral_speed  # 옆으로 이동하는 최대 속도 (m/s)
        self.creep_speed = creep_speed      # 갓길에 닿기 전까지 유지하는 최소 속도
        self.reset()

    def reset(self):
        self.state = self.CRUISE
        self.x, self.y, self.speed = self.LANE_X, 0.0, self.cruise_speed
        self.hazard = self.braking = False
        self.t_state = self.t_total = 0.0

    def _set(self, state):
        self.state, self.t_state = state, 0.0

    def trigger_emergency(self):
        """운전자가 잠들었을 때 호출. 새로 시작되면 True, 이미 진행 중이면 False"""
        if self.state != self.CRUISE:
            return False
        self.hazard = True
        self._set(self.SIGNALING)
        return True

    def cancel(self):
        """운전자가 핸들/브레이크를 직접 잡은 것으로 보고 자동 정차를 취소 (정차 완료 후에는 reset 필요)"""
        if self.state in (self.SIGNALING, self.PULLING_OVER):
            self.hazard = self.braking = False
            self._set(self.CRUISE)
            return True
        return False

    def _steer(self, target, dt):
        vx = max(-self.lateral_speed, min(self.lateral_speed, 2.0 * (target - self.x)))
        self.x += vx * dt

    def update(self, dt):
        dt = min(max(dt, 0.0), 0.25)
        self.t_state += dt
        self.t_total += dt
        if self.state == self.CRUISE:
            self.braking = False
            self.speed = min(self.cruise_speed, self.speed + 1.5 * dt)
            self._steer(self.LANE_X, dt)
        elif self.state == self.SIGNALING:                 # 비상등만 켜고 속도 유지
            if self.t_state >= self.signal_sec:
                self._set(self.PULLING_OVER)
        elif self.state == self.PULLING_OVER:              # 갓길로 이동하며 감속
            self.braking = True
            self._steer(self.SHOULDER_X, dt)
            on_shoulder = abs(self.SHOULDER_X - self.x) < 0.2
            self.speed = max(0.0 if on_shoulder else self.creep_speed, self.speed - self.decel * dt)
            if on_shoulder and self.speed == 0.0:
                self.braking = False
                self._set(self.STOPPED)
        else:                                              # STOPPED: 비상등을 켠 채 정지
            self.speed = 0.0
        self.y += self.speed * dt
