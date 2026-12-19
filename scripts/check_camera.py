# check_camera.py
# 닿는 순간 전에 카메라가 움직였는지 확인한다.
# 마네킹은 맞기 전까지 가만히 서 있으므로, 화면 속 마네킹의 키(확대·축소)와 발 높이(위아래), 앞선(좌우)이
# 처음 10프레임(높이 기준을 잰 때)보다 많이 변했다면 카메라가 움직인 것으로 본다.
#   사용: python scripts/check_camera.py
#   출력: results/camera_check.json, results/camera_check.csv (영상별 변화량과 T2 교차검증 정답 여부)
import os, sys, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np
import tekken_contact as T
from p3_final_experiments import load_set, folds, KP_YOLO, SEEDS

GAP = 3          # 닿기 직전 3프레임은 마네킹이 이미 반응할 수 있어 빼고 본다
CUT = 0.10       # 마네킹 키의 10% 넘게 변하면 "카메라가 움직임"


def mannequin_change(path, f0):
    A, M = T.load_2d(path); R = T.ruler(M)
    fs = [f for f in sorted(M) if f <= f0 - GAP]
    if R is None or len(fs) < 3:
        return None
    sc, vy, hx = [], [], []
    for f in fs:
        P = M[f]
        H = P[[27, 28], 1].mean() - P[0, 1]
        sc.append(abs(H / R["H"] - 1))                                  # 확대·축소
        vy.append(abs(P[[27, 28], 1].mean() - R["ankle"]) / R["H"])    # 위아래로 움직임
        hx.append(abs(P[11:, 0].min() - R["front"]) / R["H"])          # 좌우로 움직임
    med = lambda a: float(np.max(np.convolve(a, np.ones(3) / 3, "valid"))) if len(a) >= 3 else float(max(a))
    return dict(scale=med(sc), vertical=med(vy), horizontal=med(hx))   # 3프레임 평균의 최댓값 (한 프레임 흔들림 무시)


def main():
    clips, labels = load_set(KP_YOLO, names=None)
    names = sorted(clips)
    # T2 교차검증(5겹 x 시드 3개)에서 영상별로 맞힌 비율
    import torch
    hit = {n: [] for n in names}
    for seed in SEEDS:
        G = folds(names, labels, seed)
        for g in range(5):
            tr = [n for n in names if G[n] != g]; te = [n for n in names if G[n] == g]
            X, y = [], []
            for n in tr:
                fs = T.feat_t(clips[n], True); X += fs; y += [labels[n]] * len(fs)
            X = np.array(X, np.float32); mu = X.mean(0); sd = X.std(0) + 1e-6
            m = T.train_model(lambda: T.TempOrd(), (X - mu) / sd, np.array(y), seed)
            P = T.predict(m, (np.array([T.feat_t(clips[n], False)[0] for n in te]) - mu) / sd).argmax(1)
            for n, p in zip(te, P):
                hit[n].append(int(p == labels[n]))
    rows = []
    for n in names:
        c = T.CLASSES[labels[n]]
        ch = mannequin_change(os.path.join(KP_YOLO, c, n + ".npz"), clips[n].f0)
        if ch is None:
            continue
        moved = max(ch.values()) > CUT
        rows.append(dict(name=n, cls=c, **{k: round(v, 3) for k, v in ch.items()}, moved=int(moved),
                         acc=round(float(np.mean(hit[n])), 3)))
    with open(os.path.join(BASE, "results", "camera_check.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    mv = [r for r in rows if r["moved"]]; st = [r for r in rows if not r["moved"]]
    summ = dict(n=len(rows), moved=len(mv), still=len(st),
                acc_moved=float(np.mean([r["acc"] for r in mv])) if mv else None,
                acc_still=float(np.mean([r["acc"] for r in st])) if st else None,
                by_kind={k: sum(r[k] > CUT for r in rows) for k in ("scale", "vertical", "horizontal")},
                moved_names=[(r["name"], r["cls"], r["scale"], r["vertical"], r["horizontal"], r["acc"]) for r in mv])
    json.dump(summ, open(os.path.join(BASE, "results", "camera_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "moved_names"}, ensure_ascii=False))
    for r in summ["moved_names"]:
        print("  ", r)


if __name__ == "__main__":
    main()
