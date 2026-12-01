import cv2
import mediapipe as mp
import numpy as np
import time

# ====== 1. Mediapipe 설정 (백엔드와 동일) ======
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

bones = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

LR_WEIGHT = 2.0


def angle(v1, v2):
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 0.0
    v1u = v1 / np.linalg.norm(v1)
    v2u = v2 / np.linalg.norm(v2)
    dot = np.clip(np.dot(v1u, v2u), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def hand_angles(points):
    if points is None:
        return [0.0001] * 15
    ang = []
    for i in range(len(bones) - 1):
        v1 = points[bones[i][1]] - points[bones[i][0]]
        v2 = points[bones[i + 1][1]] - points[bones[i + 1][0]]
        ang.append(angle(v1, v2))
    return ang[:15]


def create_feature_vector(left_pts, right_pts):
    L = hand_angles(left_pts)
    R = hand_angles(right_pts)

    if left_pts is None:
        left_pts = np.zeros((21, 2), dtype=np.float32)
    if right_pts is None:
        right_pts = np.zeros((21, 2), dtype=np.float32)

    LR = []
    base = right_pts[0] - left_pts[0]
    if np.linalg.norm(base) == 0:
        LR = [0.0001] * 15
    else:
        for b in bones[:15]:
            v = left_pts[b[1]] - left_pts[b[0]]
            LR.append(angle(v, base) * LR_WEIGHT)

    return np.array(L + R + LR, dtype=np.float32)


def extract_feature_from_frame(frame):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not (result.multi_hand_landmarks and result.multi_handedness):
        print("손이 인식되지 않았습니다.")
        return None

    left_pts = None
    right_pts = None

    for hand_lm, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
        lbl = handedness.classification[0].label  # "Left" 또는 "Right"
        pts = np.array([[lm.x * w, lm.y * h] for lm in hand_lm.landmark], dtype=np.float32)

        if lbl == "Left":
            left_pts = pts
        else:
            right_pts = pts

    feat = create_feature_vector(left_pts, right_pts)
    return feat


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("웹캠을 열 수 없습니다.")
        return

    print("웹캠 켜짐.")
    print("[s] 키를 누르면 3초 뒤 자동으로 '안녕하세요' 포즈를 캡처합니다.")
    print("[q] 키를 누르면 종료합니다.")

    capture_requested = False
    capture_start_time = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 화면에 안내 텍스트 표시
        disp = frame.copy()
        h, w, _ = disp.shape

        if not capture_requested:
            cv2.putText(disp, "Press 's' then make HELLO pose (3s timer)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            elapsed = time.time() - capture_start_time
            remain = int(3 - elapsed) + 1  # 3,2,1 표시용
            if remain < 1:
                remain = 1
            cv2.putText(disp, f"Capturing in {remain} ...",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("HELLO_CAPTURE", disp)

        key = cv2.waitKey(1) & 0xFF

        # s: 3초 후 자동 캡처 시작
        if key == ord('s') and not capture_requested:
            capture_requested = True
            capture_start_time = time.time()
            print("3초 후 캡처 시작. 지금부터 '안녕하세요' 포즈 유지하세요.")

        # q: 종료
        if key == ord('q'):
            break

        # 캡처 타이밍 도달
        if capture_requested:
            elapsed = time.time() - capture_start_time
            if elapsed >= 3.0:
                feat = extract_feature_from_frame(frame)
                if feat is None:
                    print("⚠ 특징 추출 실패 (손 인식 안됨). 다시 시도하세요.")
                else:
                    values = ",".join(f"{v:.8f}" for v in feat.tolist())
                    print("\n===== 안녕하세요 CSV 행 =====")
                    print("안녕하세요," + values)
                    print("이 줄을 knn_angles_dataset_45_final.csv에서 기존 안녕하세요 행과 교체하세요.\n")
                # 한 번 캡처 후 다시 대기 상태
                capture_requested = False
                capture_start_time = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
