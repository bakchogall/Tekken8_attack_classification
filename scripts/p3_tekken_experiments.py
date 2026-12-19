# p3_tekken_experiments.py
# 철권 판정 높이(High/Middle/Low) 분류 실험. 영상(클립) 단위 교차검증으로 베이스라인과 개선안을 같은 조건에서 비교한다.
#   입력: data/raw_keypoints_mediapipe/<클래스>/*.npz  (p1_create_raw_keypoints_tekken_v4.py 결과)
#   출력: results/experiments.json  (실험별 정확도, 혼동 행렬, 클립별 예측)
#   사용: python scripts/p3_tekken_experiments.py [키포인트 폴더] [결과 파일 이름]
#   모든 영상은 30fps 로 맞춘 뒤 비교한다 (영상마다 60fps / 30fps 가 섞여 있음)
#   평가 방식 2가지: (1) 클래스별로 고르게 나눈 5겹 교차검증 x 3번 반복  (2) 캐릭터 하나씩 빼기(처음 보는 캐릭터)
#   실험
#     E0  베이스라인: p2/p3 와 같은 방식 (감지된 프레임 30개씩, 15칸 이동, 원래 좌표, 같은 MLP)
#     E1  공격 순간 구간만: 팔·다리가 가장 크게 뻗은 순간을 가운데 둔 30프레임 (학습 때는 ±6프레임 밀어 5개)
#     E2  E1 + 몸 크기 정규화 (골반 원점, 몸통 길이로 나눔)
#     E3a E1 + 드롭아웃 0.5
#     E3b E1 + 입력 줄이기 (핵심 관절 12개, 3프레임마다)
#     E3c 공격 순간 특징 7개 (뻗은 끝점 높이, 뻗은 정도, 손/발, 웅크림, 상체 세움, 끝점 최고·최저 높이)
import numpy as np, glob, os, sys, json
import torch, torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix
torch.set_num_threads(2)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = (sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, 'data', 'raw_keypoints_mediapipe')).rstrip('/\\') + os.sep   # 다른 폴더로 실험하려면 인자로 경로
OUT_DIR = os.path.join(BASE, 'results')
CLS = ['High', 'Middle', 'Low']
W = 30
END = [15, 16, 27, 28]   # 손목, 발목


def load(path):
    """30fps 로 맞춘 3D 좌표 (영상마다 60fps / 30fps 가 섞여 있어서)"""
    z = np.load(path); d = z['data']
    step = max(1, int(round(float(z['fps']) / 30))) if 'fps' in z.files else 1
    d = d[d[:, 0].astype(int) % step == 0]
    fr = d[:, 0].astype(int) // step; lm = d[:, 1].astype(int)
    T = fr.max() + 1; X = np.full((T, 33, 3), np.nan); X[fr, lm] = d[:, 2:5]
    return X


def interp(X):
    ok = np.isfinite(X[:, 0, 0]); idx = np.where(ok)[0]
    X = X[idx[0]:idx[-1] + 1]; ok = ok[idx[0]:idx[-1] + 1]; t = np.arange(len(X)); out = X.copy()
    for j in range(33):
        for c in range(3):
            out[:, j, c] = np.interp(t, t[ok], X[ok, j, c])
    return out


def baseline_windows(path):          # p2 와 똑같이: 감지된 프레임만 이어 붙여 30프레임, 15칸씩
    X = load(path); X = X[np.isfinite(X[:, 0, 0])]
    return [X[s:s + W].reshape(W, 99) for s in range(0, len(X) - W + 1, 15)]


def peak_frame(X):
    hip = X[:, [23, 24]].mean(1)
    torso = np.median(np.linalg.norm(X[:, [11, 12]].mean(1) - hip, axis=1))
    reach = np.stack([np.linalg.norm((X[:, j] - hip)[:, [0, 2]], axis=1) / torso for j in END], 1)
    ext = reach - np.median(reach[:15], 0)
    t, e = np.unravel_index(np.argmax(ext), ext.shape)
    return int(t)


def normalize(w):                     # 몸 크기·위치 차이 줄이기: 골반 원점, 몸통 길이로 나눔
    hip = w[:, [23, 24]].mean(1, keepdims=True)
    torso = np.median(np.linalg.norm(w[:, [11, 12]].mean(1) - w[:, [23, 24]].mean(1), axis=1))
    return (w - hip) / max(torso, 1e-6)


def attack_windows(path, offsets, norm=False):
    X = interp(load(path)); t = peak_frame(X); out = []
    for o in offsets:
        s = t - W // 2 + o; s = min(max(s, 0), len(X) - W)
        if s < 0: continue
        w = X[s:s + W]
        if norm: w = normalize(w)
        out.append(w.reshape(W, 99))
    return out


class MLP(nn.Module):                # 베이스라인과 같은 구조
    def __init__(self, d, k=3):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, k))
    def forward(self, x): return self.net(x)


def train_eval(Xtr, ytr, Xte, seed, epochs=30):
    torch.manual_seed(seed)
    m = MLP(int(np.prod(Xtr.shape[1:])))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); lf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32); yt = torch.tensor(ytr)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(16):
            opt.zero_grad(); loss = lf(m(Xt[idx]), yt[idx]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        tr_acc = (m(Xt).argmax(1) == yt).float().mean().item()
        p = torch.softmax(m(torch.tensor(Xte, dtype=torch.float32)), 1).numpy()
    return p, tr_acc


def folds(clips, seed, k=5):
    rng = np.random.default_rng(seed); f = {}
    for c in CLS:
        cs = [n for n in clips if clips[n] == c]; rng.shuffle(cs)
        for i, n in enumerate(cs): f[n] = i % k
    return f


def run(make_train, make_test, name, seeds=(0, 1, 2), group='fold'):
    paths = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(ROOT, '*', '*.npz'))}
    clips = {n: os.path.basename(os.path.dirname(p)) for n, p in paths.items()}
    res = []; cms = np.zeros((3, 3), int); tracc = []; clip_pred = {}
    for seed in seeds:
        if group == 'fold': G = folds(clips, seed)
        else: G = {n: n.split('_')[0] for n in clips}       # 캐릭터 하나씩 빼기
        yt_all, yp_all, ct, cp = [], [], [], []
        for g in sorted(set(G.values())):
            tr = [n for n in clips if G[n] != g]; te = [n for n in clips if G[n] == g]
            Xtr, ytr = [], []
            for n in tr:
                ws = make_train(paths[n]); Xtr += ws; ytr += [CLS.index(clips[n])] * len(ws)
            Xtr = np.array(Xtr, np.float32); mu = Xtr.mean((0, 1)); sd = Xtr.std((0, 1)) + 1e-6
            Xte_list = [(n, make_test(paths[n])) for n in te]
            Xte = np.array([w for _, ws in Xte_list for w in ws], np.float32)
            p, a = train_eval((Xtr - mu) / sd, np.array(ytr), (Xte - mu) / sd, seed); tracc.append(a)
            i = 0
            for n, ws in Xte_list:
                pp = p[i:i + len(ws)]; i += len(ws)
                y = CLS.index(clips[n]); yt_all += [y] * len(ws); yp_all += list(pp.argmax(1))
                ct.append(y); cp.append(int(pp.mean(0).argmax())); clip_pred.setdefault(n, []).append(cp[-1])
        ct, cp = np.array(ct), np.array(cp)
        res.append(((np.array(yt_all) == np.array(yp_all)).mean(), (ct == cp).mean(), f1_score(ct, cp, average='macro')))
        cms += confusion_matrix(ct, cp, labels=[0, 1, 2])
    r = np.array(res)
    out = dict(name=name, win_acc=r[:, 0].mean(), clip_acc=r[:, 1].mean(), clip_acc_sd=r[:, 1].std(),
               macro_f1=r[:, 2].mean(), train_acc=float(np.mean(tracc)), cm=cms.tolist(),
               clip_pred={n: max(set(v), key=v.count) for n, v in clip_pred.items()})
    print(f"{name}: 학습정확도 {out['train_acc']:.2f} | 구간정확도 {out['win_acc']:.2f} | 클립정확도 {out['clip_acc']:.2f}(±{out['clip_acc_sd']:.2f}) | macro-F1 {out['macro_f1']:.2f}", flush=True)
    return out



# ---- 추가 실험용 함수 ----
KEY=[11,12,13,14,15,16,23,24,25,26,27,28]
def reduced(p, offs):
    ws=attack_windows(p, offs); out=[]
    for w in ws:
        w=w.reshape(30,33,3)[::3][:,KEY]; out.append(w.reshape(10,36))
    return out
def strike_feats(X, t, e):
    hip=X[:,[23,24]].mean(1); sh=X[:,[11,12]].mean(1); ank=X[:,[27,28]].mean(1)
    torso=np.median(np.linalg.norm(sh-hip,axis=1)); j=END[e]; rel=(X[:,j]-hip)/torso
    reach=np.linalg.norm(rel[:,[0,2]],axis=1)
    return np.array([rel[t,1], reach[t], 1.0 if e>=2 else 0.0, (hip-ank)[t,1]/torso, (sh-hip)[t,1]/torso, rel[:,1].max(), rel[:,1].min()],np.float32)
def strike(p, offs):
    X=interp(load(p)); hip=X[:,[23,24]].mean(1)
    torso=np.median(np.linalg.norm(X[:,[11,12]].mean(1)-hip,axis=1))
    reach=np.stack([np.linalg.norm((X[:,j]-hip)[:,[0,2]],axis=1)/torso for j in END],1)
    ext=reach-np.median(reach[:15],0); t,e=np.unravel_index(np.argmax(ext),ext.shape)
    return [strike_feats(X,min(max(t+o,0),len(X)-1),e)[None] for o in offs]


class MLPDrop(nn.Module):
    def __init__(self, d, k=3):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, k))
    def forward(self, x): return self.net(x)


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    A = [-6, -3, 0, 3, 6]
    exps = [
        ('E0', 'E0 베이스라인(전체 구간, 원래 좌표)', baseline_windows, baseline_windows),
        ('E1', 'E1 공격 순간 구간만', lambda p: attack_windows(p, A), lambda p: attack_windows(p, [0])),
        ('E2', 'E2 E1 + 몸 크기 정규화', lambda p: attack_windows(p, A, True), lambda p: attack_windows(p, [0], True)),
        ('E3a', 'E3a E1 + 드롭아웃', lambda p: attack_windows(p, A), lambda p: attack_windows(p, [0])),
        ('E3b', 'E3b E1 + 입력 줄이기', lambda p: reduced(p, A), lambda p: reduced(p, [0])),
        ('E3c', 'E3c 공격 순간 특징 7개', lambda p: strike(p, [-2, -1, 0, 1, 2]), lambda p: strike(p, [0])),
    ]
    R = {}
    base_mlp = MLP
    for key, name, mk_tr, mk_te in exps:
        globals()['MLP'] = MLPDrop if key == 'E3a' else base_mlp
        R[key] = {'5겹': run(mk_tr, mk_te, name + ' [5겹]'),
                  '캐릭터빼기': run(mk_tr, mk_te, name + ' [캐릭터 빼기]', group='char')}
    globals()['MLP'] = base_mlp
    out_name = sys.argv[2] if len(sys.argv) > 2 else 'experiments.json'
    with open(os.path.join(OUT_DIR, out_name), 'w', encoding='utf-8') as fp:
        json.dump(R, fp, ensure_ascii=False, indent=1, default=float)
    print('저장:', os.path.join(OUT_DIR, out_name))
