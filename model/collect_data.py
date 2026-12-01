import cv2
import mediapipe as mp
import csv
import time
from feature_utils import extract_onehand_features, extract_twohand_features

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

print("=" * 50)
print("제스처 데이터 수집 프로그램")
print("=" * 50)

# 사용자 입력
hand_mode = input("수집 모드 선택 (1: 한손, 2: 양손): ").strip()
gesture_name = input("저장할 제스처 이름 입력: ").strip()
target_count = int(input("몇 장 저장할까요?: "))

# 위치 정보 포함 여부
use_position = input("위치 정보 포함? (y/n, 기본 y): ").strip().lower()
if use_position == '':
    use_position = 'y'

if use_position == 'y':
    position_info = input("위치 설명 (예: 상단, 중앙, 하단_오른쪽): ").strip()
    gesture_label = f"{gesture_name}_{position_info}"
else:
    gesture_label = gesture_name

# 모드에 따른 설정
if hand_mode == "1":
    csv_path = "gesture_onehand.csv"
    max_hands = 1
    expected_features = 92
    mode_name = "한손"
elif hand_mode == "2":
    csv_path = "gesture_twohand.csv"
    max_hands = 2
    expected_features = 194
    mode_name = "양손"
else:
    print("잘못된 입력입니다.")
    exit()

print(f"\n[설정] {mode_name} 모드")
print(f"[제스처] {gesture_label}")
print(f"[목표] {target_count}장")
print(f"[저장 경로] {csv_path}")
print("=" * 50)
print("카메라 준비 중... 제스처를 취해주세요!")
print("자동으로 0.15초마다 저장됩니다.")
print("'q' 키를 누르면 종료합니다.")
print("=" * 50)

# CSV 파일 열기
csv_file = open(csv_path, "a", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)

# 카메라 설정
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

save_count = 0
last_save = 0
error_count = 0

with mp_hands.Hands(
    max_num_hands=max_hands,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            print("카메라 읽기 실패")
            break

        h, w, _ = frame.shape
        img = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand_count = 0 if result.multi_hand_landmarks is None else len(result.multi_hand_landmarks)

        status_text = f"대기 중... ({hand_count}손 감지)"
        color = (0, 165, 255)  # 주황색

        # ==================== 한손 모드 ====================
        if hand_mode == "1" and hand_count == 1:
            hand = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            features = extract_onehand_features(hand, w, h)

            if len(features) == expected_features:
                now = time.time()
                if now - last_save > 0.15:
                    csv_writer.writerow([gesture_label] + features.tolist())
                    csv_file.flush()  # 즉시 저장
                    save_count += 1
                    last_save = now
                    print(f"✓ 저장 완료 [{save_count}/{target_count}]")

                status_text = f"저장 중: {save_count}/{target_count}"
                color = (0, 255, 0)  # 녹색
            else:
                error_count += 1
                status_text = f"Feature 오류! (길이: {len(features)})"
                color = (0, 0, 255)  # 빨간색

        # ==================== 양손 모드 ====================
        elif hand_mode == "2" and hand_count == 2:
            h1, h2 = result.multi_hand_landmarks

            # 왼손/오른손 자동 정렬 (화면 기준)
            if h1.landmark[0].x < h2.landmark[0].x:
                left, right = h1, h2
            else:
                left, right = h2, h1

            mp_drawing.draw_landmarks(img, left, mp_hands.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(img, right, mp_hands.HAND_CONNECTIONS)

            features = extract_twohand_features(left, right, w, h)

            if len(features) == expected_features:
                now = time.time()
                if now - last_save > 0.15:
                    csv_writer.writerow([gesture_label] + features.tolist())
                    csv_file.flush()
                    save_count += 1
                    last_save = now
                    print(f"✓ 저장 완료 [{save_count}/{target_count}]")

                status_text = f"저장 중: {save_count}/{target_count}"
                color = (0, 255, 0)
            else:
                error_count += 1
                status_text = f"Feature 오류! (길이: {len(features)})"
                color = (0, 0, 255)

        # 화면에 상태 표시
        cv2.putText(img, status_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(img, f"Mode: {mode_name}", (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Gesture Data Collection", img)

        # 목표 달성 시 종료
        if save_count >= target_count:
            print("\n" + "=" * 50)
            print(f"✓ 목표 달성! {target_count}장 수집 완료")
            print("=" * 50)
            break

        # 'q' 키로 중단
        if cv2.waitKey(1) == ord('q'):
            print(f"\n사용자 중단. {save_count}장 저장됨")
            break

cap.release()
csv_file.close()
cv2.destroyAllWindows()

print(f"\n최종 저장: {save_count}장")
if error_count > 0:
    print(f"⚠ Feature 오류 발생: {error_count}회")
print(f"저장 위치: {csv_path}")