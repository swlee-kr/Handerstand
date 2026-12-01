import numpy as np

# ----------------------------
# 공용 유틸 함수
# ----------------------------
def normalize(v):
    return (v - np.min(v)) / (np.ptp(v) + 1e-6)

def safe_float_array(arr):
    arr = np.array(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

def get_screen_zone(cx, cy, image_w, image_h):
    """
    화면을 9개 구역으로 나누어 위치 정보를 명확히 구분
    (상단/중단/하단) x (좌/중/우) = 9개 zone
    """
    # 세로 구분 (0: 상단, 1: 중단, 2: 하단)
    if cy < image_h * 0.33:
        v_zone = 0
    elif cy < image_h * 0.67:
        v_zone = 1
    else:
        v_zone = 2

    # 가로 구분 (0: 좌, 1: 중, 2: 우)
    if cx < image_w * 0.33:
        h_zone = 0
    elif cx < image_w * 0.67:
        h_zone = 1
    else:
        h_zone = 2

    zone = v_zone * 3 + h_zone  # 0~8 범위
    return zone

def get_position_features(cx, cy, image_w, image_h):
    """
    위치 특징을 다각도로 추출:
    1. 절대 좌표 (정규화)
    2. 화면 중심 대비 상대 위치
    3. 9개 구역 one-hot encoding
    """
    # 정규화된 절대 위치
    norm_cx = cx / image_w
    norm_cy = cy / image_h

    # 화면 중심 대비 거리 (정규화)
    dx = (cx - image_w / 2) / image_w
    dy = (cy - image_h / 2) / image_h

    # 구역 정보 (one-hot encoding)
    zone = get_screen_zone(cx, cy, image_w, image_h)
    zone_features = [0] * 9
    zone_features[zone] = 1

    return [norm_cx, norm_cy, dx, dy] + zone_features

# ============================================================
# 1) 한손 feature: 손모양 + 강화된 위치 특징
# ============================================================
def extract_onehand_features(hand_landmarks, image_w, image_h):
    pts = []
    xs, ys, zs = [], [], []

    for lm in hand_landmarks.landmark:
        x = lm.x * image_w
        y = lm.y * image_h
        z = lm.z
        pts.append([x, y, z])
        xs.append(x)
        ys.append(y)
        zs.append(z)

    pts = np.array(pts, dtype=np.float32)

    # ---------- 강화된 위치 특징 ----------
    cx, cy = np.mean(xs), np.mean(ys)
    cz = np.mean(zs)

    # 새로운 위치 특징 (13개: 2 + 2 + 9)
    position_features = get_position_features(cx, cy, image_w, image_h)

    # bounding box (정규화)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    box_w = (max_x - min_x) / image_w
    box_h = (max_y - min_y) / image_h

    # 손 크기 (카메라와의 거리 반영)
    hand_size = np.sqrt(box_w * box_h)

    # -------- 손가락 관절 간 벡터 (상대적 위치) --------
    # 손목(0번)을 기준으로 모든 관절의 상대 벡터
    wrist = pts[0]
    relative_vectors = []
    for i in range(1, len(pts)):
        v = pts[i] - wrist
        # 손 크기로 정규화 (손이 가까이/멀리 있어도 일관성 유지)
        v[0] /= (box_w + 1e-6)
        v[1] /= (box_h + 1e-6)
        relative_vectors.extend([v[0], v[1], v[2]])

    # -------- 손가락 각도 특징 (접힘 정도) --------
    finger_angles = []
    # 각 손가락별로 관절 각도 계산
    finger_indices = [
        [0, 1, 2, 3, 4],      # 엄지
        [0, 5, 6, 7, 8],      # 검지
        [0, 9, 10, 11, 12],   # 중지
        [0, 13, 14, 15, 16],  # 약지
        [0, 17, 18, 19, 20]   # 새끼
    ]

    for indices in finger_indices:
        for i in range(len(indices) - 2):
            p1 = pts[indices[i]]
            p2 = pts[indices[i+1]]
            p3 = pts[indices[i+2]]

            v1 = p2 - p1
            v2 = p3 - p2

            # 각도 계산 (코사인 유사도)
            dot = np.dot(v1, v2)
            norm = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
            angle = dot / norm
            finger_angles.append(angle)

    # ---------- 최종 feature 구성 ----------
    feature = []
    feature.extend(position_features)  # 13개: 강화된 위치 정보
    feature.append(cz)                 # 1개: depth
    feature.extend([box_w, box_h, hand_size])  # 3개: 크기 정보
    feature.extend(relative_vectors)   # 60개: 20개 관절 x 3(x,y,z)
    feature.extend(finger_angles)      # 15개: 손가락 각도

    feature = safe_float_array(feature)
    return feature  # 총 92개 feature


# ============================================================
# 2) 양손 feature: 왼손 + 오른손 + 양손 관계 특징
# ============================================================
def extract_twohand_features(left_hand, right_hand, image_w, image_h):
    # ----- 각 손 특징 추출 -----
    fL = extract_onehand_features(left_hand, image_w, image_h)
    fR = extract_onehand_features(right_hand, image_w, image_h)

    # ----- 양손 관계 특징 -----
    def get_hand_info(hand):
        xs = [lm.x * image_w for lm in hand.landmark]
        ys = [lm.y * image_h for lm in hand.landmark]
        zs = [lm.z for lm in hand.landmark]
        cx, cy, cz = np.mean(xs), np.mean(ys), np.mean(zs)
        return cx, cy, cz, xs, ys

    cxL, cyL, czL, xsL, ysL = get_hand_info(left_hand)
    cxR, cyR, czR, xsR, ysR = get_hand_info(right_hand)

    # 양손 중심 거리 (정규화)
    distLR = np.sqrt((cxL - cxR) ** 2 + (cyL - cyR) ** 2) / image_w

    # 양손 높이 차이 (정규화)
    height_diff = (cyL - cyR) / image_h

    # 양손 depth 차이
    depth_diff = czL - czR

    # 양손 상대 각도
    angle = np.arctan2(cyR - cyL, cxR - cxL)

    # 양손이 교차하는지 여부
    overlap = 1 if (min(xsL) < max(xsR) and max(xsL) > min(xsR)) else 0

    # ----- 양손 특정 손가락 간 거리 (중요한 랜드마크) -----
    # 검지 끝(8번), 엄지 끝(4번) 등
    key_points = [4, 8, 12, 16, 20]  # 각 손가락 끝
    inter_hand_distances = []

    for idx in key_points:
        xL = left_hand.landmark[idx].x * image_w
        yL = left_hand.landmark[idx].y * image_h
        xR = right_hand.landmark[idx].x * image_w
        yR = right_hand.landmark[idx].y * image_h

        dist = np.sqrt((xL - xR) ** 2 + (yL - yR) ** 2) / image_w
        inter_hand_distances.append(dist)

    # ---------- 최종 feature 구성 ----------
    feature = []
    feature.extend(fL)                      # 92개
    feature.extend(fR)                      # 92개
    feature.extend([distLR, height_diff, depth_diff, angle, overlap])  # 5개
    feature.extend(inter_hand_distances)    # 5개

    feature = safe_float_array(feature)
    return feature  # 총 194개 feature