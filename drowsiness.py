"""졸음 판단: 눈이 감겨 있는 시간을 잰다.
수업 자료(슬라이드 3, 18)의 원칙: "눈/얼굴을 못 찾은 것"과 "눈이 감긴 것"은 다르다.
 - 얼굴은 보이는데 눈이 감김      -> 눈 감김 시간(closed)에 더한다
 - 얼굴 자체가 안 보임(FACE LOST) -> 눈 감김으로 세지 않고, 따로 시간(face_lost_seconds)만 잰다"""
import time


class DrowsinessJudge:
    WARNING = "WARNING"
    PULL_OVER = "PULL_OVER"

    def __init__(self, limit_sec=1.0, pull_over_sec=2.5, repeat_event_limit=3):
        self.limit_sec = limit_sec
        self.pull_over_sec = pull_over_sec
        self.repeat_event_limit = repeat_event_limit
        self.closed_since = None
        self.lost_since = None
        self.face_lost_seconds = 0.0

    def update(self, face_found, eyes_open, now=None):
        """반환: (졸음 여부, 눈이 연속으로 감긴 시간(초))"""
        now = time.time() if now is None else now
        if not face_found:                          # 얼굴 미검출: 눈 감김이 아님
            self.closed_since = None
            if self.lost_since is None:
                self.lost_since = now
            self.face_lost_seconds = now - self.lost_since
            return False, 0.0
        self.lost_since, self.face_lost_seconds = None, 0.0
        if eyes_open:
            self.closed_since = None
            return False, 0.0
        if self.closed_since is None:
            self.closed_since = now
        closed = now - self.closed_since
        return closed >= self.limit_sec, closed

    def alert_level(self, drowsy, closed, repeated_events=0):
        if not drowsy:
            return None
        if closed >= self.pull_over_sec or repeated_events >= self.repeat_event_limit:
            return self.PULL_OVER
        return self.WARNING
