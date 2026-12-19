# p3_train_final.py
# 최종 모델 T3 학습: YOLO 골격 + 마네킹 반응으로 찾은 닿는 순간 0.5초 (15, 12, 2) + 시간축 순서형 모델(TempOrd).
#   사용: python scripts/p3_train_final.py
#   입력: data/raw_keypoints/<클래스>/*.npz   (p1_create_raw_keypoints_tekken_yolo.py 결과)
#         품질 기준(공격자를 찾은 프레임 50% 이상, 마네킹 기준을 잴 수 있음)을 통과한 영상 전체로 학습한다.
#   출력: checkpoints/final_model.pth  (가중치, 입력 표준화 값, 클래스 이름, 설정)
#         results/time_weights.png     (모델이 배운 시간 가중치: 닿는 순간 앞뒤 어느 프레임을 중요하게 보는지)
# 모델 선택은 p3_final_experiments.py 의 교차검증 결과로 했다. 테스트 영상은 여기서 쓰지 않는다.
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, torch
import tekken_contact as T
from p3_final_experiments import load_set, KP_YOLO

MODEL_PATH = os.path.join(BASE, "checkpoints", "final_model.pth")
SEED = 0


def main():
    clips, labels = load_set(KP_YOLO)
    names = sorted(clips)
    print(f"학습 영상: {len(names)}개  " + ", ".join(f"{c} {sum(labels[n] == i for n in names)}" for i, c in enumerate(T.CLASSES)))
    X, y = [], []
    for n in names:
        fs = T.feat_t3(clips[n], True); X += fs; y += [labels[n]] * len(fs)
    X = np.array(X, np.float32); y = np.array(y)
    mean = X.mean(0); std = X.std(0) + 1e-6
    print(f"입력 텐서: {X.shape}  (영상 {len(names)}개 x 닿는 순간 ±2프레임 5개, 15프레임 x 관절 12개 x (x, y) = 360)")
    m = T.train_model(lambda: T.TempOrd(), (X - mean) / std, y, SEED)
    m.eval()
    acc = (T.predict(m, (X - mean) / std).argmax(1) == y).mean()
    print(f"학습 데이터 정확도: {acc:.3f}  (참고용. 실력은 p3_final_experiments.py 의 교차검증 결과를 보세요)")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(dict(state_dict=m.state_dict(), mean=mean.tolist(), std=std.tolist(), classes=T.CLASSES,
                    model="TempOrd", window=2 * T.HALF + 1, joints=T.WINDOW_JOINTS,
                    train_clips=names, epochs=T.EPOCHS, lr=T.LR, weight_decay=T.WD, seed=SEED), MODEL_PATH)
    print("저장:", MODEL_PATH)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    w = m.time_weights().detach().numpy()
    t = np.arange(-T.HALF, T.HALF + 1)
    plt.figure(figsize=(6, 3))
    plt.bar(t, w, color="#1f6fb4")
    plt.xlabel("frame from contact (30fps)"); plt.ylabel("time weight")
    plt.title("T3 time weights"); plt.xticks(t); plt.tight_layout()
    os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
    plt.savefig(os.path.join(BASE, "results", "time_weights.png"), dpi=150)
    json.dump(dict(frames=t.tolist(), weights=w.tolist()),
              open(os.path.join(BASE, "results", "time_weights.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
