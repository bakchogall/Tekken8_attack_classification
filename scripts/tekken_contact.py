# tekken_contact.py
# 마네킹을 높이 기준으로 쓰는 특징과, 순서형(상단 > 중단 > 하단) 분류 모델.
# p3_final_experiments.py, p3_train_final.py, p4_predict_tekken.py, p5_demo_overlay.py 가 함께 쓴다.
#
# 좌표판 (마네킹 기준):
#   x = (화면 x - 마네킹 몸의 가장 앞쪽 x) / 마네킹 키   → 0 이면 마네킹 앞선, 클수록 마네킹 쪽으로 깊이 들어감
#   y = (마네킹 발목 y - 화면 y) / 마네킹 키           → 0 이면 마네킹 발, 1 이면 마네킹 머리
#   마네킹 키와 위치는 공격 전(영상 처음 10프레임) 서 있는 마네킹으로 잰다.
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["High", "Middle", "Low"]          # 모델 출력 순서: [상단, 중단, 하단]
TARGET_FPS = 30
RULER_FRAMES = 10
WINDOW_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # 양쪽 어깨·팔꿈치·손목·골반·무릎·발목
END_JOINTS = (15, 16, 27, 28)                # 손목, 발목 (공격하는 끝)
FEET = (27, 28)
HALF = 7                                     # 닿는 순간 앞뒤 7프레임 → 15프레임(0.5초)

HIP_MAX = 0.10      # 공격자 골반이 마네킹 앞선을 이만큼 넘은 프레임은 골격이 마네킹으로 넘어간 것으로 보고 뺌
JUMP_MAX = 0.30     # 공격자 골반이 한 프레임에 이만큼 넘게 튄 프레임도 추적 실패로 보고 뺌
SPEED_MIN = 0.06    # [G1 규칙] 골반 기준으로 이 속도(마네킹 키/프레임) 이상 움직인 손발만 후보
FLOOR = 0.10        # [G1 규칙] 이 높이보다 낮은 발은 "바닥에 붙은 발"
REACT = 0.20        # [T3 규칙] 마네킹 자세가 서 있을 때보다 평균 이만큼(마네킹 키 기준) 벗어나면 "맞고 반응하기 시작"
REACT_BACK = 4      # [T3 규칙] 반응 시작 직전 몇 프레임에서 공격 부위를 찾을지
MANNEQUIN_JOINTS = [0, 11, 12, 23, 24, 25, 26]   # 반응을 볼 마네킹 관절: 머리·어깨·골반·무릎


# ---------------- 데이터 읽기 ----------------
def load_2d(path):
    """npz → 공격자 화면 좌표 {프레임: (33,2)}, 마네킹 {프레임: (33,3)} (30fps 기준 프레임 번호)"""
    z = np.load(path)
    fps = float(z["fps"]) if "fps" in z.files else TARGET_FPS
    step = max(1, int(round(fps / TARGET_FPS)))
    fr = z["data"][:, 0].astype(int); img = z["image"]
    A = {f // step: img[fr == f] for f in np.unique(fr) if f % step == 0}
    M = {}
    if "mannequin" in z.files:
        for row in z["mannequin"]:
            f = int(row[0])
            if f % step == 0:
                M[f // step] = row[1:].reshape(33, 3)
    return A, M


def ruler(M):
    """공격 전 서 있는 마네킹의 발·머리 높이와 앞쪽 끝(x). 마네킹을 못 찾았으면 None"""
    fs = sorted(M)[:RULER_FRAMES]
    if not fs:
        return None
    P = np.stack([M[f] for f in fs])
    head = np.median(P[:, 0, 1]); ankle = np.median(P[:, [27, 28], 1].mean(1))
    front = np.median(P[:, 11:, 0].min(1))
    H = ankle - head
    return None if H <= 1e-3 else dict(head=head, ankle=ankle, front=front, H=H)


def to_ruler(p, R):
    """화면 좌표 (33,2) → 마네킹 기준 좌표 (33,2)"""
    return np.stack([(p[:, 0] - R["front"]) / R["H"], (R["ankle"] - p[:, 1]) / R["H"]], 1)


def valid_frames(A, R):
    """추적 실패로 보이는 프레임(골반이 마네킹 앞선을 넘음, 한 프레임에 크게 튐)을 뺀 프레임 목록"""
    fs = sorted(A); ok = []; prev = None
    for f in fs:
        h = to_ruler(A[f], R)[[23, 24]].mean(0)
        jump = 0.0 if prev is None else float(np.linalg.norm(h - prev)); prev = h
        if h[0] > HIP_MAX or jump > JUMP_MAX:
            continue
        ok.append(f)
    return ok if len(ok) >= 3 else fs


# ---------------- 닿는 순간 찾기 ----------------
def contact_v1(A, R):
    """[F1·F2 때의 처음 규칙] 손목·발목 중 마네킹 쪽으로 가장 깊이 들어간 프레임"""
    best = None
    for f in valid_frames(A, R):
        q = to_ruler(A[f], R)
        for j in END_JOINTS:
            if best is None or q[j, 0] > best[0]:
                best = (q[j, 0], f, j)
    return best[1], best[2]


def contact_moment(A, R, speed_min=SPEED_MIN, floor_rule=True):
    """[G1 규칙] 닿는 순간(프레임)과 닿는 부위(관절 번호)와 그 높이.
    1) 추적 실패 프레임을 뺀다
    2) 골반 기준으로 실제로 움직이고 있는 손발만 후보로 둔다 (직전 3프레임 동안의 속도 >= speed_min)
    3) 손이 마네킹 앞선을 넘은 영상이면, 바닥에 붙은 발(앞으로 내딛는 디딤발)은 후보에서 뺀다
    4) 남은 후보 중 마네킹 쪽으로 가장 깊이 들어간 것"""
    fs = valid_frames(A, R); cands = []
    for f in fs:
        q = to_ruler(A[f], R); hip = q[[23, 24]].mean(0)
        k = [g for g in fs if f - 3 <= g < f]
        for j in END_JOINTS:
            v = 0.0
            if k:
                q0 = to_ruler(A[k[0]], R); h0 = q0[[23, 24]].mean(0)
                v = np.linalg.norm((q[j] - hip) - (q0[j] - h0)) / max(1, f - k[0])
            cands.append((q[j, 0], f, j, q[j, 1], v))
    hand_cross = any(c[0] >= 0 and c[2] in (15, 16) for c in cands)
    use = [c for c in cands if c[4] >= speed_min and not (floor_rule and hand_cross and c[2] in FEET and c[3] < FLOOR)]
    if not use:
        use = [c for c in cands if c[4] >= speed_min] or cands
    b = max(use)
    return b[1], b[2], b[3]


def react_onset(A, M, R, thr=None, near=-0.05):
    """[T3 규칙] 마네킹이 처음 맞고 반응하기 시작한 프레임 (못 찾으면 None).
    마네킹은 맞기 전까지 가만히 서 있으므로, 서 있는 자세(처음 10프레임)에서 크게 벗어나는 첫 프레임이 실제 첫 타다.
    두 프레임 연속으로 벗어나야 하고, 그때 공격자 손발이 마네킹 근처에 있어야 한다(가려져서 생긴 흔들림 제외)."""
    thr = REACT if thr is None else thr
    fs = sorted(M)
    ref = np.median(np.stack([to_ruler(M[f][:, :2], R)[MANNEQUIN_JOINTS] for f in fs[:RULER_FRAMES]]), 0)
    dev = [(f, np.linalg.norm(to_ruler(M[f][:, :2], R)[MANNEQUIN_JOINTS] - ref, axis=1).mean()) for f in fs[RULER_FRAMES:]]
    for i in range(len(dev) - 1):
        f, d = dev[i]
        if d > thr and dev[i + 1][1] > thr:
            g = min(A, key=lambda x: abs(x - f))
            if to_ruler(A[g], R)[list(END_JOINTS), 0].max() >= near:
                return f
    return None


def contact_react(A, M, R, fallback):
    """[T3 규칙] 마네킹 반응 시작 직전 REACT_BACK 프레임 안에서 마네킹 쪽으로 가장 깊이 들어간 손발.
    반응을 못 찾으면 G1 규칙의 결과(fallback)를 쓴다. 돌려주는 값: (프레임, 관절, 높이, 반응으로 찾았는지)"""
    f1 = react_onset(A, M, R)
    if f1 is None:
        return fallback + (False,)
    fs = [f for f in valid_frames(A, R) if f1 - REACT_BACK <= f <= f1] or [min(A, key=lambda x: abs(x - f1))]
    best = None
    for f in fs:
        q = to_ruler(A[f], R)
        for j in END_JOINTS:
            if best is None or q[j, 0] > best[0]:
                best = (q[j, 0], f, j, q[j, 1])
    return best[1], best[2], best[3], True


# ---------------- 모델 입력 만들기 ----------------
class Clip:
    """영상 하나의 좌표와 닿는 순간을 한 번만 계산해 둔다"""
    def __init__(self, path):
        self.A, self.M = load_2d(path)
        self.R = ruler(self.M)
        self.ok = self.R is not None and len(self.A) >= 5
        if self.ok:
            self.f0, self.j, self.h = contact_moment(self.A, self.R)                 # G1 규칙
            self.f0_v1, self.j_v1 = contact_v1(self.A, self.R)                       # 처음 규칙 (F2)
            self.f3, self.j3, self.h3, self.reacted = contact_react(self.A, self.M, self.R, (self.f0, self.j, self.h))  # T3 규칙

    def window(self, center, offsets=(0,)):
        """닿는 순간을 가운데 둔 15프레임 × 관절 12개 × (x, y) → offsets 개수만큼 (15, 12, 2)"""
        fs = sorted(self.A); out = []
        for o in offsets:
            rows = []
            for t in range(center + o - HALF, center + o + HALF + 1):
                g = min(fs, key=lambda f: abs(f - t))          # 빈 프레임은 가장 가까운 프레임으로
                rows.append(to_ruler(self.A[g], self.R)[WINDOW_JOINTS])
            out.append(np.array(rows, np.float32))
        return out

    def snap(self):
        """[G2·Y1] 닿는 순간 요약 특징 6개:
        닿은 높이, 마네킹 앞선을 넘은 깊이, 발 여부, 공격자 골반 높이, 공격자 머리 높이, 닿는 부위의 위아래 속도"""
        A, R, f0, j = self.A, self.R, self.f0, self.j
        near = sorted(A, key=lambda f: abs(f - f0))[:3]
        Q = np.mean([to_ruler(A[f], R) for f in near], 0)
        prev = [f for f in sorted(A) if f0 - 3 <= f < f0]; vy = 0.0
        if prev:
            vy = (to_ruler(A[f0], R)[j, 1] - to_ruler(A[prev[0]], R)[j, 1]) / max(1, f0 - prev[0])
        return np.array([Q[j, 1], Q[j, 0], 1.0 if j in FEET else 0.0,
                         Q[[23, 24], 1].mean(), Q[0, 1], vy], np.float32)


def feat_t(clip, train):
    """[T1·T2 입력] G1 규칙으로 찾은 닿는 순간 주변 (15, 12, 2) 를 펴서 360. 학습 때는 ±2프레임 밀어 5개"""
    offs = (-2, -1, 0, 1, 2) if train else (0,)
    return [w.reshape(-1) for w in clip.window(clip.f0, offs)]


def feat_t3(clip, train):
    """[T3 최종 입력] 마네킹 반응으로 찾은 닿는 순간 주변 (15, 12, 2) 를 펴서 360"""
    offs = (-2, -1, 0, 1, 2) if train else (0,)
    return [w.reshape(-1) for w in clip.window(clip.f3, offs)]


def feat_f2(clip, train):
    """[F2] 처음 규칙으로 찾은 닿는 순간 주변 0.5초 (360)"""
    offs = (-2, -1, 0, 1, 2) if train else (0,)
    return [w.reshape(-1) for w in clip.window(clip.f0_v1, offs)]


def feat_h(clip, train):
    """[G1 확인용] 개선된 규칙이 고른 닿은 높이 하나"""
    return [np.array([clip.h], np.float32)]


def feat_snap6(clip, train):
    return [clip.snap()]


def feat_hfoot(clip, train):
    return [clip.snap()[[0, 2]]]


# ---------------- 모델 ----------------
class OrdLogit(nn.Module):
    """[G2·Y1] 순서형 로지스틱 회귀: 입력 (B, d) → 높이 점수 (B,) → 커트라인 2개 → (B, 3) [상단, 중단, 하단] 확률"""
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, 1)
        self.t = nn.Parameter(torch.tensor([-1.0, 1.0]))

    def forward(self, x):
        return ordinal_probs(self.w(x).squeeze(1), self.t)


class TempOrd(nn.Module):
    """[T1·T2·T3, 최종은 T3] 시간축 순서형 모델.
    입력 (B, 15, 12, 2) → 펴기 (B, 15, 24)
      → 프레임마다 같은 Linear(24→1): 장면별 높이 점수 (B, 15)
      → 시간 가중치 15개(softmax)로 합치기: 높이 점수 (B,)
      → 커트라인 2개: (B, 3) [상단, 중단, 하단] 확률
    학습할 숫자: 24 + 1 + 15 + 2 = 42개. 중간에 비선형 활성화가 없는 선형 모델이다."""
    def __init__(self, T=2 * HALF + 1, D=len(WINDOW_JOINTS) * 2):
        super().__init__()
        self.T, self.D = T, D
        self.frame = nn.Linear(D, 1)
        self.a = nn.Parameter(torch.zeros(T))
        self.t = nn.Parameter(torch.tensor([-1.0, 1.0]))

    def time_weights(self):
        return torch.softmax(self.a, 0)

    def forward(self, x):
        x = x.reshape(-1, self.T, self.D)
        s = self.frame(x).squeeze(2)                        # (B, 15)
        z = (self.time_weights() * s).sum(1)                # (B,)
        return ordinal_probs(z, self.t)


def ordinal_probs(z, t):
    t = torch.sort(t)[0]
    c1 = torch.sigmoid(t[0] - z)                            # P(하단)
    c2 = torch.sigmoid(t[1] - z)                            # P(하단 또는 중단)
    return torch.stack([1 - c2, c2 - c1, c1], 1).clamp_min(1e-6)


EPOCHS, LR, WD = 300, 0.05, 1e-3


def train_model(model, Xtr, ytr, seed, epochs=EPOCHS, lr=LR, wd=WD):
    """음의 로그우도(정답 확률의 -log)를 Adam 으로 줄인다. 데이터가 작아 매번 전체를 한 번에 본다"""
    torch.manual_seed(seed)
    m = model()
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    X = torch.tensor(Xtr, dtype=torch.float32); y = torch.tensor(ytr)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.nll_loss(torch.log(m(X)), y).backward()
        opt.step()
    return m


def predict(m, X):
    with torch.no_grad():
        return m(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy()
