"""모든 설정값을 한곳에 모았다. 실험하면서 숫자를 바꿀 때는 이 파일만 고치면 된다."""

DB_PATH = "drowsiness.db"

# ---- 졸음 판단 (눈이 안 보이는 시간, 초) ----
LIMIT_SEC = 1.0            # 이 시간 이상 -> WARNING (졸음 경고)
PULL_OVER_SEC = 2.5        # 이 시간 이상 -> PULL_OVER 경고 (강한 경고 + 음성)
ASLEEP_SEC = 4.0           # 이 시간 이상 -> 잠듦: 비상등 + 갓길 자동 정차
REPEAT_WINDOW_SEC = 30.0   # 이 시간 안에
REPEAT_EVENT_LIMIT = 3     # 졸음이 이 횟수만큼 반복되면 PULL_OVER 경고

# ---- 운전자 식별 (LBPH) ----
ID_THRESHOLD = 80.0        # 거리가 이 값보다 크면 모르는 사람 (작을수록 닮음)
ID_FRAMES = 15             # 식별에 사용할 프레임 수
ID_TIMEOUT = 8.0           # 식별 최대 대기 시간(초)

# ---- 눈 보정 ----
MIN_QUALITY = 1.0          # 등록 품질 d' 가 이 값보다 작으면 기본(Haar) 방식 사용

# ---- EAR (MediaPipe Face Landmarker, 눈 랜드마크 6점) ----
EAR_MODEL_PATH = "face_landmarker.task"   # 프로젝트 폴더에 두는 모델 파일
EAR_DEFAULT_THRESHOLD = 0.21               # 등록 정보가 없을 때 쓰는 교육용 기본값 (안전 기준 아님)
EAR_MIN_QUALITY = 1.5                      # 등록 품질 d' 가 이 값보다 작으면 EAR 맞춤 기준을 쓰지 않음
EAR_SMOOTH = 3                             # 최근 N프레임 중간값으로 EAR 떨림 줄이기

# ---- 얼굴 미검출 ----
FACE_LOST_SEC = 2.0        # 얼굴이 이 시간 이상 안 보이면 "FACE LOST" 경고 (눈 감김으로 세지 않음!)

# ---- 운전자 등록 (enroll.py) ----
OPEN_SAMPLES = 40          # 눈 뜬 얼굴 샘플 수
CLOSED_SECONDS = 3.0       # 눈 감고 있는 시간(초)
GRACE_SECONDS = 1.5        # 눈 감을 준비 시간(초)

# ---- 검증 (run_valid.py) ----
VALID_GRACE_SEC = 1.5      # 지시 후 반응 시간 (점수에 넣지 않음). 소리 지시 + 눈꺼풀 움직임까지 약 1~1.5초
VALID_REST_SEC = 4.0       # 눈 감김 사이 휴식 시간

# ---- 차량 시뮬레이션 (vehicle.py) ----
VEHICLE = dict(cruise_speed=22.0,   # 22 m/s = 약 80 km/h
               signal_sec=3.0,      # 비상등만 켜고 주변에 알리는 시간
               decel=2.5,           # 감속도 m/s^2
               lateral_speed=1.0,   # 옆으로 이동하는 최대 속도 m/s
               creep_speed=3.0)     # 갓길에 닿기 전 최소 속도 m/s


def validate():
    """잘못된 설정을 일찍 발견한다."""
    if not (0 < LIMIT_SEC < PULL_OVER_SEC < ASLEEP_SEC):
        raise ValueError("config 오류: 0 < LIMIT_SEC < PULL_OVER_SEC < ASLEEP_SEC 이어야 합니다 "
                         f"(현재 {LIMIT_SEC}, {PULL_OVER_SEC}, {ASLEEP_SEC})")
    if FACE_LOST_SEC <= 0 or EAR_SMOOTH < 1:
        raise ValueError("config 오류: FACE_LOST_SEC > 0, EAR_SMOOTH >= 1 이어야 합니다")
    if ID_THRESHOLD <= 0 or ID_FRAMES < 1:
        raise ValueError("config 오류: ID_THRESHOLD > 0, ID_FRAMES >= 1 이어야 합니다")
