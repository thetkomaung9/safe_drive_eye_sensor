실시간 운전자 졸음 감지 시스템 (OpenCV)

운전자마다 얼굴과 눈 모양이 다르므로, 먼저 운전자를 등록하고 → 운전할 때 누구인지 식별한 뒤 → 그 사람에게 맞춘 기준으로 졸음을 감지합니다.

동작 순서
[등록 enroll.py] 눈 뜬 얼굴 40장 + 눈 감은 얼굴 -> 얼굴 사진, 눈 위치, 눈 뜸/감김 기준값을 DB에 저장
[운전 main.py] 웹캠 -> 운전자 식별(LBPH) -> 그 사람의 눈 기준으로 뜸/감김 판단
-> 눈 감김이 길어지면 WARNING -> PULL_OVER(안전 정차) 경고 -> 기록을 DB에 저장
파일 구조 (클래스 1개 = 파일 1개)
파일 클래스 역할
camera.py Camera 웹캠 영상 읽기 (좌우 반전)
detector.py FaceEyeDetector 전처리, 얼굴·눈 검출 (Haar Cascade)
face_id.py FaceIdentifier 운전자 얼굴 식별 (LBPH)
eye_state.py EyeOpenness 눈 뜸/감김 측정 + 운전자별 보정
drowsiness.py DrowsinessJudge 눈 감김 시간으로 졸음 판단 (WARNING / PULL_OVER)
alarm.py Alarm 경고음, 음성 안내
database.py EventDB SQLite: 운전자, 얼굴 샘플, 눈 기준, 세션, 졸음 기록
enroll.py - 운전자 등록
main.py - 실시간 감지 실행
report.py - 저장된 기록 보기
run_valid.py - 실제 웹캠 검증 (조명/안경 조건별 성능 표)
실행 방법
pip uninstall opencv-python # 이미 설치돼 있다면 먼저 제거 (contrib 버전과 충돌)
pip install -r requirements.txt # opencv-contrib-python 4.x 필요 (5.x에는 CascadeClassifier가 없음)

python enroll.py --name 이름 # 1) 운전자 등록 (SPACE로 단계 진행)
python main.py # 2) 얼굴로 운전자 자동 식별 후 감지 (종료: q 또는 ESC)
python main.py --driver 이름 # 이름으로 직접 선택
python main.py --guest # 등록 없이 기본 방식으로 실행
python report.py # 3) 운전자 / 졸음 기록 보기
조정할 값
main.py: LIMIT_SEC, PULL_OVER_SEC (졸음 판단 시간), ID_THRESHOLD (얼굴 식별 기준, 기본 80)
화면 아래 eye 점수 / thr 기준값을 보면서, 눈을 뜨고 감을 때 점수가 기준값을 오르내리는지 확인하세요.
등록 결과의 d' 값이 클수록 눈 뜸/감김이 잘 구분됩니다 (2 이상 GOOD, 1~2 FAIR, 1 미만이면 기본 방식으로 동작).
기록은 drowsiness.db에 저장됩니다 (이전 버전 DB도 자동으로 업그레이드됩니다).
검증 (run_valid.py)

조명과 안경 조건을 바꿔 가며 실제 웹캠으로 성능을 측정합니다. 화면 지시(눈 뜸 / 눈 감김)가 정답이 되고, 같은 영상에서 기본(Haar) 방식과 개인맞춤 방식을 동시에 비교합니다. (1회 약 1분)

python run_valid.py --driver 이름 --lighting bright --glasses no
python run_valid.py --driver 이름 --lighting normal --glasses no
python run_valid.py --driver 이름 --lighting dim --glasses no
python run_valid.py --driver 이름 --lighting normal --glasses yes
python run_valid.py --driver 이름 --lighting dim --glasses yes
python run_valid.py --report # 결과 표 출력 + validation_report.md 저장
조건마다 2~3회 반복하면 결과가 더 믿을 만합니다 (같은 조건은 자동으로 합산).
측정 지표: Precision, Recall, F1, 정확도, 오경보 횟수, 경고 성공률, 경고까지 걸린 시간, 얼굴 식별률, FPS
원본 결과는 validation_results.csv, 표는 validation_report.md에 저장되고, 검증 환경(OS/CPU/RAM/Python/OpenCV/웹캠)도 함께 기록됩니다.
양성 = 눈 감김. Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R)
