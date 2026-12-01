import base64
from math import degrees, acos
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ==============================
# CSV 로드
# ==============================
CSV = Path(__file__).resolve().parent / "knn_angles_dataset_45_final.csv"
print("CSV 로드 시도:", CSV)

df = pd.read_csv(CSV, encoding="utf-8-sig")
print("CSV 로드 완료, 데이터 개수:", len(df))
print("CSV SHAPE:", df.shape)

LABELS = df["label"].values
X = df.drop(columns=["label"]).values  # (N, 45)

# 거리 기준
DIST_THRESHOLD = 400.0


def knn_predict(feature_vec: np.ndarray, k: int = 4):
    dists = np.linalg.norm(X - feature_vec, axis=1)
    idx = np.argsort(dists)[:k]
    labels = LABELS[idx]
    cnt = Counter(labels)
    best_label = cnt.most_common(1)[0][0]
    min_dist = float(dists[idx[0]])
    return best_label, min_dist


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
    return degrees(acos(dot))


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


def decode_base64_image(data_url: str):
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url

    try:
        img_data = base64.b64decode(encoded)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print("base64 디코딩 오류:", e)
        return None


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FrameRequest(BaseModel):
    frame: str


@app.get("/health")
async def health():
    return {"status": "ok", "samples": len(df), "features": X.shape[1]}


@app.post("/recognize_sign")
async def recognize_sign(req: FrameRequest):
    frame = decode_base64_image(req.frame)
    if frame is None:
        print("프레임 디코딩 실패")
        return {"text": "", "confidence": 0.0}

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not (result.multi_hand_landmarks and result.multi_handedness):
        print("손 인식 안 됨")
        return {"text": "", "confidence": 0.0}

    print("손 감지됨")

    left_pts = None
    right_pts = None

    for hand_lm, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
        lbl = handedness.classification[0].label
        pts = np.array([[lm.x * w, lm.y * h] for lm in hand_lm.landmark], dtype=np.float32)

        if lbl == "Left":
            left_pts = pts
        else:
            right_pts = pts

    feat = create_feature_vector(left_pts, right_pts)
    pred_label, min_dist = knn_predict(feat)

    print(f"예측: {pred_label}, 거리: {min_dist}")

    if min_dist > DIST_THRESHOLD:
        print("거리 너무 큼 → 결과 무시")
        return {"text": "", "confidence": 0.0}

    confidence = (DIST_THRESHOLD - min_dist) / DIST_THRESHOLD
    confidence = max(0.0, min(1.0, confidence))

    print(f"최종 예측 반환: {pred_label}, confidence: {confidence:.3f}")

    return {"text": str(pred_label), "confidence": confidence}
