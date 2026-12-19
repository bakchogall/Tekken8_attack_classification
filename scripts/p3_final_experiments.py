# p3_final_experiments.py
# G1 ~ T2 실험 (p3_tekken_experiments.py: E0~E3c, p3_contact_experiments.py: F1·F2 에 이어지는 실험).
#   사용: python scripts/p3_final_experiments.py
#   입력: data/raw_keypoints_mediapipe/<클래스>/*.npz  (MediaPipe 골격, p1_create_raw_keypoints_tekken_v4.py)
#         data/raw_keypoints/<클래스>/*.npz            (YOLO 골격, p1_create_raw_keypoints_tekken_yolo.py)
#   출력: results/final_experiments.json
#   평가: 영상 단위. 5겹 교차검증(클래스 비율 유지) x 시드 3개 평균 / 캐릭터 하나씩 빼기 x 시드 3개 평균
#   비교를 공정하게 하려고, MediaPipe 품질 기준을 통과한 같은 영상 83개로 두 골격을 비교하고,
#   최종 모델(T2)은 YOLO 품질 기준을 통과한 영상 전체(90개)로도 잰다.
import os, sys, glob, json
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, cv2, torch, torch.nn as nn
import tekken_contact as T

KP_MP = os.path.join(BASE, "data", "raw_keypoints_mediapipe")
KP_YOLO = os.path.join(BASE, "data", "raw_keypoints")
VIDEOS = os.path.join(BASE, "data", "raw_videos")
OUT = os.path.join(BASE, "results", "final_experiments.json")
SEEDS = (0, 1, 2)


def quality_ok(path):
    """품질 기준: 공격자를 찾은 프레임 50% 이상, 마네킹 기준을 잴 수 있음"""
    cls, n = path.split(os.sep)[-2], os.path.basename(path)[:-4]
    vids = glob.glob(os.path.join(VIDEOS, cls, n + ".*"))
    z = np.load(path)
    if vids:
        tot = int(cv2.VideoCapture(vids[0]).get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(z["fps"]) if "fps" in z.files else 30.0
        step = max(1, int(round(fps / 30)))
        if tot and len(z["chosen"]) / ((tot + step - 1) // step) < 0.5:
            return False
    A, M = T.load_2d(path)
    return T.ruler(M) is not None


def load_set(kp_dir, names=None):
    clips, labels = {}, {}
    for c in T.CLASSES:
        for p in sorted(glob.glob(os.path.join(kp_dir, c, "*.npz"))):
            n = os.path.basename(p)[:-4]
            if names is not None and n not in names:
                continue
            if names is None and not quality_ok(p):
                continue
            k = T.Clip(p)
            if k.ok:
                clips[n] = k; labels[n] = T.CLASSES.index(c)
    return clips, labels


def folds(names, labels, seed, k=5):
    rng = np.random.default_rng(seed); f = {}
    for c in range(3):
        cs = sorted(n for n in names if labels[n] == c); rng.shuffle(cs)
        for i, n in enumerate(cs):
            f[n] = i % k
    return f


class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__(); L = []; p = d
        for h in hidden:
            L += [nn.Linear(p, h), nn.ReLU()]; p = h
        L.append(nn.Linear(p, 3)); self.net = nn.Sequential(*L)

    def forward(self, x):
        return torch.softmax(self.net(x), 1)


def train_mlp(Xtr, ytr, seed, hidden=(128, 64), wd=0.0, epochs=30):
    """MLP: 교수님 베이스라인과 같은 학습 방식 (Adam 0.001, 배치 16, CrossEntropy)"""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    m = MLP(Xtr.shape[1], hidden); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    X = torch.tensor(Xtr); y = torch.tensor(ytr)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(16):
            opt.zero_grad(); nn.functional.nll_loss(torch.log(m(X[idx]) + 1e-9), y[idx]).backward(); opt.step()
    return m


class TempConv(nn.Module):
    """[T 변형] 이웃 3프레임을 보는 1D 합성곱(필터 8개) + ReLU 를 넣은 버전 (비교용)"""
    def __init__(self, T_=15, D=24, hid=8):
        super().__init__(); self.T, self.D = T_, D
        self.conv = nn.Sequential(nn.Conv1d(D, hid, 3, padding=1), nn.ReLU())
        self.frame = nn.Linear(hid, 1); self.a = nn.Parameter(torch.zeros(T_)); self.t = nn.Parameter(torch.tensor([-1.0, 1.0]))

    def forward(self, x):
        x = self.conv(x.reshape(-1, self.T, self.D).transpose(1, 2)).transpose(1, 2)
        return T.ordinal_probs((torch.softmax(self.a, 0) * self.frame(x).squeeze(2)).sum(1), self.t)


def threshold_fit(h, y):
    """[G1 확인용] 높이 하나로 커트라인 2개를 전부 대입해 가장 잘 맞는 위치를 찾는다 (학습 모델 아님)"""
    best = None; cand = np.sort(h)
    for a in cand:
        for b in cand[cand > a]:
            acc = (np.where(h >= b, 0, np.where(h >= a, 1, 2)) == y).mean()
            if best is None or acc > best[0]:
                best = (acc, a, b)
    return best[1], best[2]


def evaluate(clips, labels, feat, kind, group, **kw):
    names = sorted(clips); accs = []; cm = np.zeros((3, 3), int)
    for seed in SEEDS:
        G = folds(names, labels, seed) if group == "fold" else {n: n.split("_")[0] for n in names}
        ok = 0
        for g in sorted(set(G.values())):
            tr = [n for n in names if G[n] != g]; te = [n for n in names if G[n] == g]
            Xtr, ytr = [], []
            for n in tr:
                fs = feat(clips[n], True); Xtr += fs; ytr += [labels[n]] * len(fs)
            Xtr = np.array(Xtr, np.float32); Xte = np.array([feat(clips[n], False)[0] for n in te], np.float32)
            if kind == "threshold":
                a, b = threshold_fit(Xtr[:, 0], np.array(ytr))
                pred = np.where(Xte[:, 0] >= b, 0, np.where(Xte[:, 0] >= a, 1, 2))
            else:
                mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
                Xn, Xt = (Xtr - mu) / sd, (Xte - mu) / sd
                if kind == "mlp":
                    m = train_mlp(Xn, np.array(ytr), seed, **kw)
                else:
                    d = Xn.shape[1]
                    ctor = {"ord": lambda: T.OrdLogit(d), "temp": lambda: T.TempOrd(), "tempconv": lambda: TempConv()}[kind]
                    m = T.train_model(ctor, Xn, np.array(ytr), seed)
                pred = T.predict(m, Xt).argmax(1)
            for n, p in zip(te, pred):
                cm[labels[n], p] += 1; ok += int(p == labels[n])
        accs.append(ok / len(names))
    return dict(acc=float(np.mean(accs)), sd=float(np.std(accs)),
                per_class=[float(cm[i, i] / cm[i].sum()) for i in range(3)], cm=cm.tolist())


EXPS = [
    # (이름, 설명, 골격, 특징, 모델 종류, 추가 설정)
    ("G1", "닿는 순간 규칙 개선 + 높이 하나 커트라인(학습 모델 아님)", "mp", T.feat_h, "threshold", {}),
    ("G2-MLP", "G1 규칙 + 요약 특징 6개 + 작은 MLP(16)", "mp", T.feat_snap6, "mlp", dict(hidden=(16,), wd=0.01, epochs=60)),
    ("G2", "G1 규칙 + [닿은 높이, 발 여부] + 순서형 로지스틱", "mp", T.feat_hfoot, "ord", {}),
    ("T1", "닿는 순간 0.5초 (15,12,2) + 시간축 순서형 모델", "mp", T.feat_t, "temp", {}),
    ("T1-CNN", "T1 + 1D 합성곱·ReLU (비교용)", "mp", T.feat_t, "tempconv", {}),
    ("F2-YOLO", "F2 와 같은 입력·MLP, 골격만 YOLO", "yolo", T.feat_f2, "mlp", {}),
    ("Y1", "G2 방식(요약 특징 6개 순서형), 골격만 YOLO", "yolo", T.feat_snap6, "ord", {}),
    ("T2", "T1 과 같은 모델, 골격만 YOLO", "yolo", T.feat_t, "temp", {}),
    ("T3", "T2 + 닿는 순간을 마네킹이 반응하기 시작한 순간으로 (최종)", "yolo", T.feat_t3, "temp", {}),
]


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    mp, mp_y = load_set(KP_MP)
    print(f"MediaPipe 품질 기준 통과: {len(mp)}개")
    same = set(mp)
    yo, yo_y = load_set(KP_YOLO, names=same)
    yo_all, yo_all_y = load_set(KP_YOLO)
    print(f"YOLO (같은 {len(yo)}개), YOLO 품질 기준 통과 전체: {len(yo_all)}개")
    res = {"clips": {"mediapipe": len(mp), "yolo_same": len(yo), "yolo_all": len(yo_all)}}
    for name, desc, sk, feat, kind, kw in EXPS:
        clips, labels = (mp, mp_y) if sk == "mp" else (yo, yo_y)
        r = dict(desc=desc, fold=evaluate(clips, labels, feat, kind, "fold", **kw),
                 char=evaluate(clips, labels, feat, kind, "char", **kw))
        res[name] = r
        print(f"{name:8s} 5겹 {r['fold']['acc']:.3f}  캐릭터빼기 {r['char']['acc']:.3f}  "
              f"상/중/하 {'/'.join(f'{v:.2f}' for v in r['fold']['per_class'])}  {desc}", flush=True)
    for name, feat in (("T2-all", T.feat_t), ("T3-all", T.feat_t3)):
        r = dict(desc=f"{name[:2]}, YOLO 품질 기준 통과 전체", fold=evaluate(yo_all, yo_all_y, feat, "temp", "fold"),
                 char=evaluate(yo_all, yo_all_y, feat, "temp", "char"))
        res[name] = r
        print(f"{name:8s} 5겹 {r['fold']['acc']:.3f}  캐릭터빼기 {r['char']['acc']:.3f}  "
              f"상/중/하 {'/'.join(f'{v:.2f}' for v in r['fold']['per_class'])}", flush=True)
    res["T3-reacted"] = sum(k.reacted for k in yo_all.values())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
