# 실시간 운전자 졸음 감지 시스템 (OpenCV)

운전자마다 얼굴과 눈 모양이 다르므로, **먼저 운전자를 등록**하고 → 운전할 때 **누구인지 식별**한 뒤 → **그 사람에게 맞춘 기준**으로 졸음을 감지합니다.

## 동작 순서
```
[등록 enroll.py]  눈 뜬 얼굴 40장 + 눈 감은 얼굴 -> 얼굴 사진, 눈 위치, 눈 뜸/감김 기준값을 DB에 저장
[운전 main.py]    웹캠 -> 운전자 식별(LBPH) -> 그 사람의 눈 기준으로 뜸/감김 판단
                  -> 눈 감김이 길어지면 WARNING -> PULL_OVER(안전 정차) 경고 -> 기록을 DB에 저장
```

## 파일 구조 (클래스 1개 = 파일 1개)
| 파일 | 클래스 | 역할 |
|---|---|---|
| camera.py | Camera | 웹캠 영상 읽기 (좌우 반전) |
| detector.py | FaceEyeDetector | 전처리, 얼굴·눈 검출 (Haar Cascade) |
| face_id.py | FaceIdentifier | 운전자 얼굴 식별 (LBPH) |
| eye_state.py | EyeOpenness | 눈 뜸/감김 측정 + 운전자별 보정 |
| drowsiness.py | DrowsinessJudge | 눈 감김 시간으로 졸음 판단 (WARNING / PULL_OVER) |
| alarm.py | Alarm | 경고음, 음성 안내 |
| database.py | EventDB | SQLite: 운전자, 얼굴 샘플, 눈 기준, 세션, 졸음 기록 |
| enroll.py | - | 운전자 등록 |
| main.py | - | 실시간 감지 실행 |
| vehicle.py | Vehicle | 차량 모델(시뮬레이션): 비상등 → 갓길 이동·감속 → 정차 |
| road_view.py | RoadView | 도로 시뮬레이션 화면 |
| config.py | - | 모든 설정값(시간 기준, 식별 기준 등)을 한곳에 모음 |
| manage_drivers.py | - | 운전자 목록 / 정보 / 이름 변경 / 삭제 |
| show_pipeline.py | - | 영상처리 9단계를 한 장으로 시각화 (발표/보고서 그림) |
| report.py | - | 저장된 기록 보기 |
| run_valid.py | - | 실제 웹캠 검증 (조명/안경 조건별 성능 표) |

## 실행 방법
```
pip uninstall opencv-python        # 이미 설치돼 있다면 먼저 제거 (contrib 버전과 충돌)
pip install -r requirements.txt    # opencv-contrib-python 4.x 필요 (5.x에는 CascadeClassifier가 없음)

python enroll.py --name 이름        # 1) 운전자 등록 (SPACE로 단계 진행)
python main.py                      # 2) 얼굴로 운전자 자동 식별 후 감지 (종료: q 또는 ESC)
python main.py --driver 이름        #    이름으로 직접 선택
python main.py --guest              #    등록 없이 기본 방식으로 실행
python report.py                    # 3) 운전자 / 졸음 기록 보기
```

## 단계별 경고와 자동 정차
| 눈 감김 시간 | 단계 | 동작 |
|---|---|---|
| 1.0초 이상 | WARNING (졸음) | 경고음 + 화면 경고 |
| 2.5초 이상 (또는 30초 안에 3번 반복) | PULL_OVER 경고 | 강한 경고음 + "안전하게 정차하세요" 음성 |
| 4.0초 이상 (`ASLEEP_SEC`) | **잠듦 → 자동 정차** | 비상등 3초 점멸 → 갓길로 이동하며 감속 → 갓길에 정차 (비상등 유지) |

- 시뮬레이션 창(Vehicle Simulation)에 도로와 차가 표시됩니다. 끄려면 `python main.py --no-sim`
- 자동 정차가 시작되면 눈을 떠도 멈추지 않습니다. 운전자가 직접 개입하는 경우에만 취소됩니다.
  시뮬레이션에서는 **`c` 키 = 운전자가 핸들/브레이크를 잡음(취소)**, **`r` 키 = 시뮬레이션 초기화**
- 자동 정차 / 정차 완료 / 운전자 개입은 DB에 기록됩니다 (`python report.py`).
- **주의:** 이 코드는 시뮬레이션입니다. 실제 자동차를 제어하는 용도가 아닙니다.

## 조정할 값
- 모든 설정은 **`config.py`** 한 파일에 있습니다: `LIMIT_SEC`, `PULL_OVER_SEC`, `ASLEEP_SEC` (졸음 / 정차 경고 / 잠듦 판단 시간), `ID_THRESHOLD` (얼굴 식별 기준, 기본 80) 등. 순서가 틀리면 실행할 때 오류로 알려줍니다.
- 화면 아래 `eye 점수 / thr 기준값`을 보면서, 눈을 뜨고 감을 때 점수가 기준값을 오르내리는지 확인하세요.
- 등록 결과의 `d'` 값이 클수록 눈 뜸/감김이 잘 구분됩니다 (2 이상 GOOD, 1~2 FAIR, 1 미만이면 기본 방식으로 동작).
- 기록은 `drowsiness.db`에 저장됩니다 (이전 버전 DB도 자동으로 업그레이드됩니다).

## 검증 (run_valid.py)
조명과 안경 조건을 바꿔 가며 실제 웹캠으로 성능을 측정합니다. 화면 지시(눈 뜸 / 눈 감김)가 정답이 되고,
같은 영상에서 **기본(Haar)** 방식과 **개인맞춤** 방식을 동시에 비교합니다. (1회 약 1분)

```
python run_valid.py --driver 이름 --lighting bright --glasses no
python run_valid.py --driver 이름 --lighting normal --glasses no
python run_valid.py --driver 이름 --lighting dim    --glasses no
python run_valid.py --driver 이름 --lighting normal --glasses yes
python run_valid.py --driver 이름 --lighting dim    --glasses yes
python run_valid.py --report        # 결과 표 출력 + validation_report.md 저장
```
- 조건마다 2~3회 반복하면 결과가 더 믿을 만합니다 (같은 조건은 자동으로 합산).
- 측정 지표: Precision, Recall, F1, 정확도, 오경보 횟수, 경고 성공률, 경고까지 걸린 시간, 얼굴 식별률, FPS
- 원본 결과는 `validation_results.csv`, 표는 `validation_report.md`에 저장되고, 검증 환경(OS/CPU/RAM/Python/OpenCV/웹캠)도 함께 기록됩니다.
- 양성 = 눈 감김. Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R)

## 운전자 관리 (개인정보)
얼굴 사진은 **이 컴퓨터의 `drowsiness.db` 파일에만** 저장되고 밖으로 전송되지 않습니다. 언제든 지울 수 있습니다.
```
python manage_drivers.py list                       # 등록된 운전자 목록
python manage_drivers.py info 이름                  # 상세 정보
python manage_drivers.py rename 옛이름 새이름
python manage_drivers.py delete 이름                # 얼굴 사진 + 눈 기준값 삭제 (주행 기록은 Guest로 남음)
python manage_drivers.py delete 이름 --delete-history   # 주행/졸음 기록까지 모두 삭제
```

## 테스트
```
python -m unittest discover -s tests -t . -v
```
졸음 판단, 차량 시뮬레이션, 데이터베이스(예전 DB 업그레이드 포함), 눈 보정, 얼굴 식별, 설정값을 카메라 없이 자동으로 검사합니다.

## 영상처리 단계 시각화 (show_pipeline.py)
```
python show_pipeline.py                      # 웹캠 실시간, s = 그림 저장, q = 종료
python show_pipeline.py --image 사진.jpg      # 사진 한 장 -> pipeline_demo.png
```
원본 -> 그레이스케일 -> 히스토그램 평활화 -> 가우시안 블러 -> Haar 얼굴/눈 영역 -> 눈 확대 -> Sobel 경계 -> 어두운 픽셀 이진화 -> LBP 질감

## EAR 방식 추가 (수업 자료 반영)

수업 흐름: Haar 얼굴/눈 → Face Landmarker(478점) → **EAR** → 시간 누적 → 경고

- `ear_state.py` : 눈 6점으로 EAR 계산, 운전자별 기준값(뜸/감김 샘플, d' 품질) 보정
- 등록(`enroll.py`)할 때 EAR 도 함께 저장 → `python manage_drivers.py info 이름` 에서 확인
- `python main.py --method auto|ear|personal|haar` (auto: EAR → Sobel → Haar 순서로 사용)
- **얼굴/눈을 못 찾은 것(FACE LOST)은 눈 감김이 아니다**: 경고 문구만 표시하고 자동 정차는 하지 않음
- `python run_valid.py` 는 Haar / 개인 Sobel / EAR 세 방법을 같은 영상으로 동시에 비교 (미검출 프레임 별도 집계)
- 필요: `pip install "mediapipe>=0.10.14,<0.11"` 과 프로젝트 폴더의 `face_landmarker.task`
  (모델 다운로드: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
- 주의: 교육용 시뮬레이션입니다. 임계값은 안전 기준이 아니며 실제 차량/운전자 안전 장치에 사용하지 마세요.
