# p3_contact_experiments.py
# 마네킹 기준 특징(F1, F2) 실험. p3_tekken_experiments.py(E0~E3c)에 이어지는 실험이다.
#   사용: python scripts/p3_contact_experiments.py [키포인트 폴더]
#         키포인트 폴더를 안 주면 data/raw_keypoints_mediapipe 에서 품질 기준(골격을 찾은 프레임 50% 이상,
#         마네킹 기준을 잴 수 있음)을 통과한 영상만 골라 쓴다.
#   출력: results/contact_experiments.json
#   평가: 5겹 교차검증 x 3번 반복 / 캐릭터 하나씩 빼기 (클립 단위 정확도)
#   실험: E0 베이스라인, E1 공격 순간 0.5초(자기 몸 기준), E3c 특징 7개(자기 몸 기준),
#         F1 닿는 순간 팔다리 높이·깊이 18개(마네킹 기준), F2 닿는 순간 0.5초(마네킹 기준),
#         F1 + 추적 실패 프레임 거르기 + 모델 크기 3가지, 최고 F1 + E1 합치기
import os, sys, glob, shutil, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np, cv2
import contact_features as C


def quality_dir():
    """품질 기준을 통과한 영상만 임시 폴더에 모은다"""
    src = os.path.join(BASE, 'data', 'raw_keypoints_mediapipe'); dst = tempfile.mkdtemp(prefix='tekken_kp_')
    for c in ('High', 'Middle', 'Low'):
        os.makedirs(os.path.join(dst, c))
        for p in sorted(glob.glob(os.path.join(src, c, '*.npz'))):
            n = os.path.splitext(os.path.basename(p))[0]
            vids = glob.glob(os.path.join(BASE, 'data', 'raw_videos', c, n + '.*'))
            tot = int(cv2.VideoCapture(vids[0]).get(cv2.CAP_PROP_FRAME_COUNT)) if vids else 0
            if tot and len(np.load(p)['chosen']) / tot < 0.5:
                print('  제외(골격 부족):', n); continue
            A, M = C.load_2d(p)
            if C.ruler(M) is None:
                print('  제외(마네킹 기준 없음):', n); continue
            shutil.copyfile(p, os.path.join(dst, c, n + '.npz'))
    return dst


DATA = sys.argv[1] if len(sys.argv) > 1 else quality_dir()
import json, importlib.util
sys.argv = [sys.argv[0], DATA, 'tmp.json']
spec = importlib.util.spec_from_file_location('E', os.path.join(HERE, 'p3_tekken_experiments.py')); E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
def pad(X, n):
    return X if len(X) >= n else np.concatenate([X, np.repeat(X[-1:], n - len(X), 0)])
def e0(p):
    X = E.load(p); X = X[np.isfinite(X[:, 0, 0])]; X = pad(X, 30)
    return [X[s:s + 30].reshape(30, 99) for s in range(0, len(X) - 30 + 1, 15)]
def peak8(X):
    hip = X[:, [23, 24]].mean(1); torso = np.median(np.linalg.norm(X[:, [11, 12]].mean(1) - hip, axis=1))
    reach = np.stack([np.linalg.norm((X[:, j] - hip)[:, [0, 2]], axis=1) / torso for j in E.END], 1)
    ext = reach - np.median(reach[:8], 0); t, e = np.unravel_index(np.argmax(ext), ext.shape); return int(t), int(e)
def e1(p, offs, W=15):
    X = pad(E.interp(E.load(p)), W); t, _ = peak8(X); out = []
    for o in offs:
        s = min(max(t - W // 2 + o, 0), len(X) - W); out.append(X[s:s + W].reshape(W, 99))
    return out
def e3c(p, offs):
    X = E.interp(E.load(p)); t, e = peak8(X)
    return [E.strike_feats(X, min(max(t + o, 0), len(X) - 1), e)[None] for o in offs]
def f1(p, offs):
    f, _ = C.contact_features_v2(p); return [f[None]] if f is not None else []
def f2(p, offs):
    return C.contact_window(p, offs)
R = {}
for key, name, tr, te in [
    ('E0', 'E0 베이스라인', e0, e0),
    ('E1', 'E1 공격 순간 0.5초 (자기 몸 기준)', lambda p: e1(p, [-3, -2, 0, 2, 3]), lambda p: e1(p, [0])),
    ('E3c', 'E3c 공격 순간 특징 7개 (자기 몸 기준)', lambda p: e3c(p, [-1, 0, 1]), lambda p: e3c(p, [0])),
    ('F1', 'F1 닿는 순간 팔다리 높이 (마네킹 기준)', lambda p: f1(p, [0]), lambda p: f1(p, [0])),
    ('F2', 'F2 닿는 순간 0.5초 동작 (마네킹 기준)', lambda p: f2(p, [-2, -1, 0, 1, 2]), lambda p: f2(p, [0])),
]:
    R[key] = {'5겹': E.run(tr, te, name + ' [5겹]'), '캐릭터빼기': E.run(tr, te, name + ' [캐릭터 빼기]', group='char')}

import torch, torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix
CLS = ['High', 'Middle', 'Low']
paths = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(DATA, '*', '*.npz'))}
clips = {n: os.path.basename(os.path.dirname(p)) for n, p in paths.items()}

def pad(X, n): return X if len(X) >= n else np.concatenate([X, np.repeat(X[-1:], n - len(X), 0)])
def peak8(X):
    hip = X[:, [23, 24]].mean(1); torso = np.median(np.linalg.norm(X[:, [11, 12]].mean(1) - hip, axis=1))
    reach = np.stack([np.linalg.norm((X[:, j] - hip)[:, [0, 2]], axis=1) / torso for j in E.END], 1)
    ext = reach - np.median(reach[:8], 0); t, e = np.unravel_index(np.argmax(ext), ext.shape); return int(t)
def e1(p, offs, W=15):
    X = pad(E.interp(E.load(p)), W); t = peak8(X); out = []
    for o in offs:
        s = min(max(t - W // 2 + o, 0), len(X) - W); out.append(X[s:s + W].reshape(-1))
    return out
def f1(p, offs=None):
    f, _ = C.contact_features_v2(p); return [f]

class Net(nn.Module):
    def __init__(s, d, hidden, drop=0.0):
        super().__init__(); layers = []; prev = d
        for h in hidden: layers += [nn.Linear(prev, h), nn.ReLU()] + ([nn.Dropout(drop)] if drop else []); prev = h
        layers.append(nn.Linear(prev, 3)); s.net = nn.Sequential(*layers)
    def forward(s, x): return s.net(x)

def fit_predict(Xtr, ytr, Xte, seed, hidden=(128, 64), wd=0.0, epochs=30):
    torch.manual_seed(seed); m = Net(Xtr.shape[1], hidden)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd); lf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(16):
            opt.zero_grad(); lf(m(Xt[idx]), yt[idx]).backward(); opt.step()
    m.eval()
    with torch.no_grad(): return torch.softmax(m(torch.tensor(Xte)), 1).numpy()

FEAT = {}
def feats(kind, n, train):
    key = (kind, n, train)
    if key not in FEAT:
        p = paths[n]
        FEAT[key] = f1(p) if kind == 'F1' else e1(p, [-3, -2, 0, 2, 3] if train else [0])
    return FEAT[key]

def cv_probs(kind, seed, group, hidden, wd):
    G = E.folds(clips, seed) if group == 'fold' else {n: n.split('_')[0] for n in clips}
    P = {}
    for g in sorted(set(G.values())):
        tr = [n for n in clips if G[n] != g]; te = [n for n in clips if G[n] == g]
        Xtr = []; ytr = []
        for n in tr:
            fs = feats(kind, n, True); Xtr += fs; ytr += [CLS.index(clips[n])] * len(fs)
        Xtr = np.array(Xtr, np.float32); mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
        for n in te:
            Xte = (np.array(feats(kind, n, False), np.float32) - mu) / sd
            P[n] = fit_predict((Xtr - mu) / sd, np.array(ytr), Xte, seed, hidden, wd).mean(0)
    return P

def score(Ps):
    accs = []; cms = np.zeros((3, 3), int)
    for P in Ps:
        yt = [CLS.index(clips[n]) for n in P]; yp = [int(P[n].argmax()) for n in P]
        accs.append(np.mean(np.array(yt) == np.array(yp))); cms += confusion_matrix(yt, yp, labels=[0, 1, 2])
    return np.mean(accs), np.std(accs), cms

R2 = {}
def report(name, Pf, Pc):
    a, s, cm = score(Pf); b, t, _ = score(Pc)
    R2[name] = dict(fold=a, fold_sd=s, char=b, char_sd=t, cm=cm.tolist())
    print(f'{name}: 5겹 {a:.2f}(±{s:.2f}) | 캐릭터 빼기 {b:.2f}(±{t:.2f}) | 혼동 {cm.tolist()}', flush=True)

seeds = (0, 1, 2)
C.FILTER_TRACKING = False; FEAT.clear()
P_f1_old = ([cv_probs('F1', s, 'fold', (128, 64), 0) for s in seeds], [cv_probs('F1', s, 'char', (128, 64), 0) for s in seeds])
report('F1 (이전, 추적 실패 거르기 없음)', *P_f1_old)
C.FILTER_TRACKING = True; FEAT.clear()
P = {}
for name, hid, wd in [('F1 + 추적실패 거르기 / MLP 128-64', (128, 64), 0.0),
                      ('F1 + 추적실패 거르기 / MLP 32, wd 1e-3', (32,), 1e-3),
                      ('F1 + 추적실패 거르기 / MLP 16, wd 1e-2', (16,), 1e-2)]:
    P[name] = ([cv_probs('F1', s, 'fold', hid, wd) for s in seeds], [cv_probs('F1', s, 'char', hid, wd) for s in seeds])
    report(name, *P[name])
PE1 = ([cv_probs('E1', s, 'fold', (128, 64), 0) for s in seeds], [cv_probs('E1', s, 'char', (128, 64), 0) for s in seeds])
report('E1 (자기 몸 기준, 비교용)', *PE1)
best = max(P, key=lambda k: R2[k]['fold'] + R2[k]['char'])
ens = tuple([{n: (a[n] + b[n]) / 2 for n in a} for a, b in zip(P[best][i], PE1[i])] for i in (0, 1))
report(f'합치기: [{best}] + E1 확률 평균', *ens)
os.makedirs(os.path.join(BASE, 'results'), exist_ok=True)
with open(os.path.join(BASE, 'results', 'contact_experiments.json'), 'w', encoding='utf-8') as fp:
    json.dump({'E0~F2': R, 'F1 개선': R2}, fp, ensure_ascii=False, indent=1, default=float)
print('저장: results/contact_experiments.json')
