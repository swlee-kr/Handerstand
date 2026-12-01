import cv2
import mediapipe as mp
import numpy as np
from feature_utils import extract_onehand_features, extract_twohand_features

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

print("=" * 60)
print("Feature 디버깅 도구")
print("=" * 60)
print("이 프로그램은 실시간으로 feature를 추출하고 문제를 진단합니다.")
print("'q' 키를 눌러 종료하세요.")
print("=" * 60)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

with mp_hands.Hands(
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        img = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand_count = 0 if result.multi_hand_landmarks is None else len(result.multi_hand_landmarks)

        # 화면 초기화
        cv2.rectangle(img, (0, 0), (w, 200), (0, 0, 0), -1)

        y_offset = 30

        # ==================== 한손 ====================
        if hand_count == 1:
            hand = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            try:
                features = extract_onehand_features(hand, w, h)

                cv2.putText(img, f"1 HAND DETECTED", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                y_offset += 30

                cv2.putText(img, f"Feature Length: {len(features)}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 25

                cv2.putText(img, f"Expected: 92", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 30

                if len(features) == 92:
                    cv2.putText(img, "STATUS: OK", (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # 위치 정보 표시
                    cx = features[0] * w
                    cy = features[1] * h

                    # 구역 표시
                    zone_features = features[4:13]
                    zone = np.argmax(zone_features) if np.max(zone_features) > 0 else -1

                    zone_names = [
                        "상단_좌", "상단", "상단_우",
                        "중앙_좌", "중앙", "중앙_우",
                        "하단_좌", "하단", "하단_우"
                    ]

                    y_offset += 30
                    cv2.putText(img, f"Position: {zone_names[zone] if zone >= 0 else 'Unknown'}",
                                (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                    # 화면에 구역 그리기
                    for i in range(1, 3):
                        cv2.line(img, (int(w * i / 3), 0), (int(w * i / 3), h), (100, 100, 100), 1)
                        cv2.line(img, (0, int(h * i / 3)), (w, int(h * i / 3)), (100, 100, 100), 1)

                    # 손 중심 표시
                    cv2.circle(img, (int(cx), int(cy)), 10, (0, 255, 255), -1)

                else:
                    cv2.putText(img, f"STATUS: ERROR (길이 불일치)", (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                print(f"[한손] Feature 길이: {len(features)}, 예상: 92")

            except Exception as e:
                cv2.putText(img, f"ERROR: {str(e)[:30]}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                print(f"[한손 오류] {e}")

        # ==================== 양손 ====================
        elif hand_count == 2:
            h1, h2 = result.multi_hand_landmarks

            # 왼손/오른손 자동 정렬
            if h1.landmark[0].x < h2.landmark[0].x:
                left, right = h1, h2
            else:
                left, right = h2, h1

            mp_drawing.draw_landmarks(img, left, mp_hands.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(img, right, mp_hands.HAND_CONNECTIONS)

            try:
                features = extract_twohand_features(left, right, w, h)

                cv2.putText(img, f"2 HANDS DETECTED", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                y_offset += 30

                cv2.putText(img, f"Feature Length: {len(features)}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 25

                cv2.putText(img, f"Expected: 194", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 30

                if len(features) == 194:
                    cv2.putText(img, "STATUS: OK", (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # 양손 거리 정보
                    dist_lr = features[184] * w  # 정규화된 거리를 픽셀로 복원
                    y_offset += 30
                    cv2.putText(img, f"Hand Distance: {dist_lr:.1f}px", (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                    # 왼손/오른손 중심 표시
                    def get_center(hand):
                        xs = [lm.x * w for lm in hand.landmark]
                        ys = [lm.y * h for lm in hand.landmark]
                        return int(np.mean(xs)), int(np.mean(ys))

                    cxL, cyL = get_center(left)
                    cxR, cyR = get_center(right)

                    cv2.circle(img, (cxL, cyL), 10, (255, 0, 0), -1)  # 왼손: 파랑
                    cv2.circle(img, (cxR, cyR), 10, (0, 0, 255), -1)  # 오른손: 빨강
                    cv2.line(img, (cxL, cyL), (cxR, cyR), (0, 255, 255), 2)  # 연결선

                else:
                    cv2.putText(img, f"STATUS: ERROR (길이 불일치)", (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                print(f"[양손] Feature 길이: {len(features)}, 예상: 194")

            except Exception as e:
                cv2.putText(img, f"ERROR: {str(e)[:30]}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                print(f"[양손 오류] {e}")

        # ==================== 손 없음 ====================
        else:
            cv2.putText(img, f"NO HANDS DETECTED", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            y_offset += 30
            cv2.putText(img, "Show your hand(s) to camera", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Feature Debug", img)

        if cv2.waitKey(1) == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("\n디버깅 종료")