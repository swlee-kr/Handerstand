import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("제스처 인식 모델 학습")
print("=" * 60)

# 학습할 모드 선택
mode = input("학습 모드 선택 (1: 한손, 2: 양손, 3: 둘 다): ").strip()

def train_model(csv_path, expected_features, model_name, label_name):
    """모델 학습 함수"""
    print(f"\n{'=' * 60}")
    print(f"[{model_name}] 학습 시작")
    print(f"{'=' * 60}")

    # 데이터 로드
    try:
        df = pd.read_csv(csv_path, header=None)
        print(f"✓ 데이터 로드 완료: {len(df)}개 샘플")
    except FileNotFoundError:
        print(f"✗ 파일을 찾을 수 없습니다: {csv_path}")
        return False

    # 레이블과 특징 분리
    labels = df.iloc[:, 0]
    features = df.iloc[:, 1:].astype(float)

    # Feature 길이 검증
    if features.shape[1] != expected_features:
        print(f"✗ Feature 길이 오류: 예상 {expected_features}, 실제 {features.shape[1]}")
        return False

    print(f"✓ Feature 길이 검증 완료: {features.shape[1]}개")

    # 클래스 분포 확인
    print(f"\n[클래스 분포]")
    class_counts = labels.value_counts()
    for gesture, count in class_counts.items():
        print(f"  {gesture}: {count}개")

    # 데이터 부족 경고
    if len(class_counts) < 2:
        print("⚠ 경고: 클래스가 2개 미만입니다. 더 많은 제스처를 수집하세요.")

    for gesture, count in class_counts.items():
        if count < 30:
            print(f"⚠ 경고: '{gesture}' 샘플이 부족합니다 ({count}개). 최소 50개 권장.")

    # 레이블 인코딩
    le = LabelEncoder()
    y = le.fit_transform(labels)

    # Feature 정규화 (KNN 성능 향상)
    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)

    # 학습/테스트 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    print(f"\n[데이터 분할]")
    print(f"  학습 데이터: {len(X_train)}개")
    print(f"  테스트 데이터: {len(X_test)}개")

    # K값 최적화 (교차 검증)
    print(f"\n[K값 최적화 중...]")
    best_k = 3
    best_score = 0

    for k in range(1, min(11, len(X_train))):
        knn_temp = KNeighborsClassifier(n_neighbors=k, weights='distance')
        scores = cross_val_score(knn_temp, X_train, y_train, cv=min(5, len(X_train)), scoring='accuracy')
        avg_score = scores.mean()
        print(f"  K={k}: {avg_score:.4f}")

        if avg_score > best_score:
            best_score = avg_score
            best_k = k

    print(f"✓ 최적 K값: {best_k} (정확도: {best_score:.4f})")

    # 최종 모델 학습
    knn = KNeighborsClassifier(n_neighbors=best_k, weights='distance')
    knn.fit(X_train, y_train)

    # 평가
    train_score = knn.score(X_train, y_train)
    test_score = knn.score(X_test, y_test)

    print(f"\n[성능 평가]")
    print(f"  학습 정확도: {train_score:.4f}")
    print(f"  테스트 정확도: {test_score:.4f}")

    if train_score - test_score > 0.15:
        print("⚠ 과적합 의심: 더 많은 데이터를 수집하거나 K값을 높이세요.")

    # 상세 리포트
    y_pred = knn.predict(X_test)
    print(f"\n[분류 보고서]")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion Matrix 시각화
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f'{model_name} Confusion Matrix')
    plt.ylabel('실제')
    plt.xlabel('예측')
    plt.tight_layout()

    cm_filename = f'confusion_matrix_{label_name}.png'
    plt.savefig(cm_filename)
    print(f"✓ Confusion Matrix 저장: {cm_filename}")
    plt.close()

    # 모델 저장
    model_filename = f"knn_model_{label_name}.pkl"
    encoder_filename = f"label_encoder_{label_name}.pkl"
    scaler_filename = f"scaler_{label_name}.pkl"

    joblib.dump(knn, model_filename)
    joblib.dump(le, encoder_filename)
    joblib.dump(scaler, scaler_filename)

    print(f"\n✓ 모델 저장 완료:")
    print(f"  - {model_filename}")
    print(f"  - {encoder_filename}")
    print(f"  - {scaler_filename}")

    return True

# ==================== 학습 실행 ====================
success = True

if mode in ["1", "3"]:
    success &= train_model(
        csv_path="gesture_onehand.csv",
        expected_features=92,
        model_name="한손 제스처",
        label_name="onehand"
    )

if mode in ["2", "3"]:
    success &= train_model(
        csv_path="gesture_twohand.csv",
        expected_features=194,
        model_name="양손 제스처",
        label_name="twohand"
    )

print("\n" + "=" * 60)
if success:
    print("✓ 모든 모델 학습 완료!")
else:
    print("✗ 일부 모델 학습 실패")
print("=" * 60)