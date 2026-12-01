import cv2
import mediapipe as mp
import numpy as np
import time
import joblib
from collections import deque
from feature_utils import extract_onehand_features, extract_twohand_features

# =============================================
# 모델 로드
# =============================================
print("모델 로딩 중...")

try:
    knn_one = joblib.load("knn_model_onehand.pkl")
    label_one = joblib.load("label_encoder_onehand.pkl")
    scaler_one = joblib.load("scaler_onehand.pkl")
    print("✓ 한손 모델 로드 완료")
    onehand_available = True
except:
    print("✗ 한손 모델 없음")
    onehand_available = False

try:
    knn_two = joblib.load("knn_model_twohand.pkl")
    label_two = joblib.load("label_encoder_twohand.pkl")
    scaler_two = joblib.load("scaler_twohand.pkl")
    print("✓ 양손 모델 로드 완료")
    twohand_available = True
except:
    print("✗ 양손 모델 없음")
    twohand_available = False

if not onehand_available and not twohand_available:
    print("사용 가능한 모델이 없습니다. 먼저 train_model.py를 실행하세요.")
    exit()

# Mediapipe 설정
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# 카메라 설정
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\n" + "=" * 60)
print("실시간 제스처 인식 시작")
print("=" * 60)
print("사용법:")
print("  - 한 손 또는 양손을 카메라에 보여주세요")
print("  - 's' 키: 스무딩 토글")
print("  - 'd' 키: 디버그 모드 토글")
print("  - 'q' 키: 종료")
print("=" * 60)

# 예측 스무딩을 위한 버퍼
prediction_buffer = deque(maxlen=5)
last_pred_time = 0
prediction_text = "손을 보여주세요"
confidence = 0.0

# 설정
SMOOTHING = True
DEBUG_MODE = False
PREDICTION_INTERVAL = 0.15  # 예측 간격 (초)

with mp_hands.Hands(
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
) as hands:

    fps_buffer = deque(maxlen=30)
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("카메라 읽기 실패")
            break

        # FPS 계산
        current_time = time.time()
        fps_buffer.append(1.0 / (current_time - last_time + 1e-6))
        last_time = current_time
        fps = np.mean(fps_buffer)

        h, w, _ = frame.shape
        img = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand_count = 0 if result.multi_hand_landmarks is None else len(result.multi_hand_landmarks)

        current_prediction = None
        current_confidence = 0.0

        # =============================================
        # 손 감지 안됨
        # =============================================
        if hand_count == 0:
            current_prediction = "손 없음"
            prediction_buffer.clear()

        # =============================================
        # 한손 감지
        # =============================================
        elif hand_count == 1 and onehand_available:
            hand = result.multi_hand_landmarks[0]

            # 손 그리기 (스타일 개선)
            mp_drawing.draw_landmarks(
                img, hand, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # Feature 추출
            features = extract_onehand_features(hand, w, h)

            if len(features) == 92:
                now = time.time()
                if now - last_pred_time > PREDICTION_INTERVAL:
                    # 정규화
                    features_scaled = scaler_one.transform([features])

                    # 예측
                    pred = knn_one.predict(features_scaled)[0]
                    proba = knn_one.predict_proba(features_scaled)[0]
                    current_confidence = np.max(proba)

                    current_prediction = label_one.inverse_transform([pred])[0]
                    last_pred_time = now

                    if DEBUG_MODE:
                        print(f"[한손] {current_prediction} (신뢰도: {current_confidence:.2f})")
            else:
                current_prediction = f"Feature 오류 (길이: {len(features)})"

        # =============================================
        # 양손 감지
        # =============================================
        elif hand_count == 2 and twohand_available:
            h1, h2 = result.multi_hand_landmarks

            # 왼손/오른손 자동 정렬
            if h1.landmark[0].x < h2.landmark[0].x:
                left, right = h1, h2
            else:
                left, right = h2, h1

            # 양손 그리기
            mp_drawing.draw_landmarks(
                img, left, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            mp_drawing.draw_landmarks(
                img, right, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # Feature 추출
            features = extract_twohand_features(left, right, w, h)

            if len(features) == 194:
                now = time.time()
                if now - last_pred_time > PREDICTION_INTERVAL:
                    # 정규화
                    features_scaled = scaler_two.transform([features])

                    # 예측
                    pred = knn_two.predict(features_scaled)[0]
                    proba = knn_two.predict_proba(features_scaled)[0]
                    current_confidence = np.max(proba)

                    current_prediction = label_two.inverse_transform([pred])[0]
                    last_pred_time = now

                    if DEBUG_MODE:
                        print(f"[양손] {current_prediction} (신뢰도: {current_confidence:.2f})")
            else:
                current_prediction = f"Feature 오류 (길이: {len(features)})"

        # =============================================
        # 예측 스무딩
        # =============================================
        if current_prediction:
            if SMOOTHING and current_prediction not in ["손 없음", "Feature 오류"]:
                prediction_buffer.append(current_prediction)

                # 가장 많이 등장한 예측 선택
                if len(prediction_buffer) >= 3:
                    from collections import Counter
                    prediction_text = Counter(prediction_buffer).most_common(1)[0][0]
                    confidence = current_confidence
                else:
                    prediction_text = current_prediction
                    confidence = current_confidence
            else:
                prediction_text = current_prediction
                confidence = current_confidence

        # =============================================
        # 화면 표시
        # =============================================
        # 배경 박스
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

        # 예측 결과
        color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)
        cv2.putText(img, prediction_text, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

        # 신뢰도 표시
        if confidence > 0:
            cv2.putText(img, f"Confidence: {confidence:.2%}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # 상태 정보
        status_y = h - 80
        cv2.putText(img, f"FPS: {fps:.1f}", (10, status_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"Hands: {hand_count}", (10, status_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"Smoothing: {'ON' if SMOOTHING else 'OFF'}", (10, status_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Gesture Recognition", img)

        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            SMOOTHING = not SMOOTHING
            print(f"Smoothing: {'ON' if SMOOTHING else 'OFF'}")
        elif key == ord('d'):
            DEBUG_MODE = not DEBUG_MODE
            print(f"Debug Mode: {'ON' if DEBUG_MODE else 'OFF'}")

cap.release()
cv2.destroyAllWindows()
print("\n프로그램 종료")