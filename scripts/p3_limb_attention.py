# p3_limb_attention.py
# [T4 실험] 공격 부위와 판정 순간을 모델이 공격자 동작에서 직접 고르게 한다. 마네킹 접촉(T3 의 반응 순간)은 구간 중심만 참고.
#   손목·발목 4개 x 프레임마다 동작 특징 10개(위치, 골반 기준 속도, 화면 속도, 빠르기, 뻗은 정도, 발 여부, 골반·머리 높이)
#   -> 학습된 '공격 점수'로 (프레임, 부위) 칸에 softmax 가중치 -> 그 칸들의 높이 점수 가중 평균 -> 커트라인 2개
#   사용: python scripts/p3_limb_attention.py      출력: results/exp_t4.json
#   결과: T3 보다 좋아지지 않아(특히 중단) 최종 모델은 T3 로 유지
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn as nn
import tekken_contact as T
import p3_final_experiments as E

LIMBS = [15, 16, 27, 28]
def limb_feats(clip, center, half, offs):
    fs = sorted(clip.A); out = []
    for o in offs:
        rows = []; prev = None
        for t in range(center + o - half - 1, center + o + half + 1):
            g = min(fs, key=lambda f: abs(f - t)); q = T.to_ruler(clip.A[g], clip.R); hip = q[[23, 24]].mean(0)
            cur = np.stack([q[j] for j in LIMBS]); rel = cur - hip
            if prev is not None:
                v = rel - prev[1]; vabs = cur - prev[0]
                feat = np.concatenate([cur, v, vabs[:, :1], np.linalg.norm(v, axis=1, keepdims=True), np.linalg.norm(rel, axis=1, keepdims=True),
                                       np.array([[0], [0], [1], [1]], np.float32), np.repeat([[hip[1], q[0, 1]]], 4, 0)], 1)
                rows.append(feat)
            prev = (cur, rel)
        out.append(np.array(rows, np.float32))          # (2*half+1, 4, F)
    return out
F = 10   # x, y, vx_rel, vy_rel, vx_abs, speed, reach, is_foot, hip_y, head_y

class LimbAttn(nn.Module):
    """공격 점수 a(t,l) = 학습된 선형식(동작 특징) + 시간 편향 → 124칸 softmax → 높이 점수 h(t,l) 의 가중 평균 → 커트라인 2개"""
    def __init__(s, Tn, use_time_bias=True):
        super().__init__(); s.Tn = Tn
        s.att = nn.Linear(F, 1); s.hgt = nn.Linear(F, 1)
        s.tb = nn.Parameter(torch.zeros(Tn)) if use_time_bias else None
        s.t = nn.Parameter(torch.tensor([-1.0, 1.0]))
    def weights(s, x):
        a = s.att(x).squeeze(-1)                                  # (B, T, 4)
        if s.tb is not None: a = a + s.tb[None, :, None]
        return torch.softmax(a.reshape(len(x), -1), 1).reshape(a.shape)
    def forward(s, x):
        x = x.reshape(len(x), s.Tn, 4, F)
        z = (s.weights(x) * s.hgt(x).squeeze(-1)).sum((1, 2))
        return T.ordinal_probs(z, s.t)

def evaluate(clips, labels, center_key, half, group, tb=True):
    names = sorted(clips); accs = []; cm = np.zeros((3, 3), int)
    for seed in E.SEEDS:
        G = E.folds(names, labels, seed) if group == "fold" else {n: n.split("_")[0] for n in names}
        ok = 0
        for g in sorted(set(G.values())):
            tr = [n for n in names if G[n] != g]; te = [n for n in names if G[n] == g]
            Xtr, ytr = [], []
            for n in tr:
                fs = limb_feats(clips[n], getattr(clips[n], center_key), half, (-2, -1, 0, 1, 2)); Xtr += fs; ytr += [labels[n]] * len(fs)
            Xtr = np.array(Xtr); mu = Xtr.reshape(-1, F).mean(0); sd = Xtr.reshape(-1, F).std(0) + 1e-6
            mu[7] = 0; sd[7] = 1                                    # 발 여부는 그대로
            Xte = np.array([limb_feats(clips[n], getattr(clips[n], center_key), half, (0,))[0] for n in te])
            m = T.train_model(lambda: LimbAttn(2 * half + 1, tb), (Xtr - mu) / sd, np.array(ytr), seed)
            pred = T.predict(m, (Xte - mu) / sd).argmax(1)
            for n, p in zip(te, pred):
                cm[labels[n], p] += 1; ok += int(p == labels[n])
        accs.append(ok / len(names))
    return float(np.mean(accs)), [float(cm[i, i] / cm[i].sum()) for i in range(3)], cm.tolist()

if __name__ == "__main__":
    mp, _ = E.load_set(E.KP_MP); same = set(mp)
    yo, yo_y = E.load_set(E.KP_YOLO, names=same); ya, ya_y = E.load_set(E.KP_YOLO)
    res = {}
    for tag, ck, half, tb in [("T4 f3 ±15", "f3", 15, True), ("T4 f3 ±10", "f3", 10, True), ("T4 f0 ±15", "f0", 15, True), ("T4 f3 ±15 시간편향없음", "f3", 15, False)]:
        r = {}
        for st, cl, lb in (("83", yo, yo_y), ("90", ya, ya_y)):
            a5, pc, cm = evaluate(cl, lb, ck, half, "fold", tb); ac, _, _ = evaluate(cl, lb, ck, half, "char", tb)
            r[st] = dict(fold=a5, char=ac, per_class=pc, cm=cm)
        res[tag] = r
        print(f"{tag:24s} 83: {r['83']['fold']:.3f}/{r['83']['char']:.3f} ({'/'.join(f'{v:.2f}' for v in r['83']['per_class'])})  90: {r['90']['fold']:.3f}/{r['90']['char']:.3f}", flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(HERE), "results", "exp_t4.json"), "w"), ensure_ascii=False, indent=1)
