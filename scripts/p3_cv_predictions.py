# p3_cv_predictions.py
# 최종 모델(T3)의 교차검증(5겹 x 시드 3개) 예측을 영상별로 저장한다 → 자주 틀리는 영상을 다시 보는 실패 분석용
#   사용: python scripts/p3_cv_predictions.py      출력: results/cv_predictions_T3.csv
import os, sys, csv
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np
import tekken_contact as T
from p3_final_experiments import load_set, folds, KP_YOLO, SEEDS


def main():
    clips, labels = load_set(KP_YOLO); names = sorted(clips)
    preds = {n: [] for n in names}
    for seed in SEEDS:
        G = folds(names, labels, seed)
        for g in range(5):
            tr = [n for n in names if G[n] != g]; te = [n for n in names if G[n] == g]
            X, y = [], []
            for n in tr:
                fs = T.feat_t3(clips[n], True); X += fs; y += [labels[n]] * len(fs)
            X = np.array(X, np.float32); mu = X.mean(0); sd = X.std(0) + 1e-6
            m = T.train_model(lambda: T.TempOrd(), (X - mu) / sd, np.array(y), seed)
            P = T.predict(m, (np.array([T.feat_t3(clips[n], False)[0] for n in te]) - mu) / sd)
            for n, p in zip(te, P):
                preds[n].append(p)
    with open(os.path.join(BASE, "results", "cv_predictions_T3.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["name", "true", "pred_majority", "correct_of_3", "p_high", "p_middle", "p_low", "contact_by_reaction", "contact_height"])
        for n in names:
            P = np.mean(preds[n], 0); votes = [int(np.argmax(p)) for p in preds[n]]
            maj = max(set(votes), key=votes.count)
            w.writerow([n, T.CLASSES[labels[n]], T.CLASSES[maj], sum(v == labels[n] for v in votes),
                        *[round(float(v), 3) for v in P], int(clips[n].reacted), round(float(clips[n].h3), 3)])
    print("저장: results/cv_predictions_T3.csv")


if __name__ == "__main__":
    main()
