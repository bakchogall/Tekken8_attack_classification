# contact_features.py
# "마네킹을 자로 쓴" 공격 높이 특징.
#   - 마네킹의 맞은 반응은 보지 않는다. 마네킹은 영상 처음(공격 전) 서 있는 자세만 기준(자)으로 쓴다.
#   - 공격자의 손·팔꿈치·무릎·발 중에서 마네킹 쪽으로 가장 깊이 들어간 순간을 "닿는 순간"으로 보고,
#     그 부위가 마네킹 몸의 어느 높이(발=0, 머리=1)에 있는지를 잰다.
import numpy as np

TARGET_FPS = 30
PARTS = {"hand": [15, 16], "elbow": [13, 14], "knee": [25, 26], "foot": [27, 28]}
PART_NAMES = list(PARTS)
RULER_FRAMES = 10          # 마네킹 기준을 잴 때 쓰는 처음 프레임 수 (30fps 기준, 약 0.33초)
TOPK = 3                   # 닿는 순간 주변에서 평균 낼 프레임 수
FEATURE_NAMES = ["닿는 부위 높이(마네킹 발=0, 머리=1)", "닿는 부위 높이 - 마네킹 골반 높이",
                 "들어간 깊이", "움직인 정도", "공격자 골반 높이", "공격자 머리 높이",
                 "손", "팔꿈치", "무릎", "발"]


def _step(z):
    fps = float(z["fps"]) if "fps" in z.files else TARGET_FPS
    return max(1, int(round(fps / TARGET_FPS)))


def load_2d(path):
    """공격자와 마네킹의 화면 좌표를 30fps 기준 프레임 사전으로"""
    z = np.load(path); step = _step(z)
    d = z["data"]; img = z["image"]
    fr = d[:, 0].astype(int)
    A = {}
    for f in np.unique(fr):
        if f % step: continue
        A[f // step] = img[fr == f]
    M = {}
    if "mannequin" in z.files:
        for row in z["mannequin"]:
            f = int(row[0])
            if f % step: continue
            M[f // step] = row[1:].reshape(33, 3)
    return A, M


def ruler(M):
    """공격 전(영상 처음) 마네킹의 머리·어깨·골반·무릎·발 높이와 앞쪽 끝(x)"""
    fs = sorted(M)[:RULER_FRAMES]
    if not fs:
        return None
    P = np.stack([M[f] for f in fs])                      # (n, 33, 3)
    head = np.median(P[:, 0, 1]); sh = np.median(P[:, [11, 12], 1].mean(1))
    hip = np.median(P[:, [23, 24], 1].mean(1)); knee = np.median(P[:, [25, 26], 1].mean(1))
    ank = np.median(P[:, [27, 28], 1].mean(1))
    front = np.median(P[:, 11:, 0].min(1))                 # 몸에서 가장 왼쪽(공격자 쪽) x
    H = ank - head
    if H <= 1e-3:
        return None
    return dict(head=head, shoulder=sh, hip=hip, knee=knee, ankle=ank, front=front, H=H)


def contact_features(path):
    A, M = load_2d(path)
    R = ruler(M)
    if R is None or len(A) < 5:
        return None, None
    best = []                                              # (움직인 정도, 프레임, 부위, 관절)
    fs = sorted(A)
    rest = {}                                              # 처음 자세에서 각 관절의 골반 기준 위치
    for part, js in PARTS.items():
        for j in js:
            rest[j] = np.median(np.stack([A[f][j, :2] - A[f][[23, 24], :2].mean(0) for f in fs[:RULER_FRAMES]]), 0)
    for f in fs:
        p = A[f]; hipc = p[[23, 24], :2].mean(0)
        for part, js in PARTS.items():
            for j in js:
                rel = p[j, :2] - hipc
                if rel[0] <= rest[j][0]:                   # 마네킹 쪽(오른쪽)으로 나가지 않은 움직임은 공격이 아님
                    continue
                # 처음 자세보다 골반 기준으로 얼마나 움직였나 (서 있는 발은 거의 0, 차는 발·지르는 손은 큼)
                best.append((float(np.linalg.norm(rel - rest[j])) / R["H"], f, part, j))
    if not best:
        return None, None
    best.sort(key=lambda t: -t[0])
    ext, f0, part, j = best[0]           # ext: 처음 자세 대비 움직인 정도
    depth = (A[f0][j, 0] - R["front"]) / R["H"]           # 마네킹 앞쪽 끝보다 얼마나 들어갔나
    # 같은 관절이 가장 깊이 들어간 프레임 TOPK 개 평균 (흔들림 줄이기)
    same = [b for b in best if b[3] == j][:TOPK]
    ys = [A[b[1]][j, 1] for b in same]
    y = float(np.mean(ys))
    p0 = A[f0]
    hA = (R["ankle"] - p0[[23, 24], 1].mean()) / R["H"]   # 공격자 골반 높이 (마네킹 기준)
    headA = (R["ankle"] - p0[0, 1]) / R["H"]
    feat = [(R["ankle"] - y) / R["H"], (R["hip"] - y) / R["H"], depth, ext, hA, headA] + \
           [1.0 if part == n else 0.0 for n in PART_NAMES]
    return np.array(feat, np.float32), dict(contact_frame=f0, part=part)


# ---------------- 버전 2: 부위를 하나로 고르지 않고, 닿는 순간 공격자 팔다리 전체를 마네킹 기준으로 ----------------
JOINTS = [13, 14, 15, 16, 25, 26, 27, 28]          # 팔꿈치, 손목, 무릎, 발목 (좌우)
WINDOW_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FEATURE_NAMES_V2 = [f"{n}_{k}" for n in ["L팔꿈치", "R팔꿈치", "L손", "R손", "L무릎", "R무릎", "L발", "R발"]
                    for k in ["높이", "깊이"]] + ["공격자 골반 높이", "공격자 머리 높이"]


def _to_ruler(p, R):
    """화면 좌표 → 마네킹 기준 좌표 (x: 마네킹 앞쪽 끝=0, 마네킹 키=1 / y: 마네킹 발=0, 머리=1)"""
    return np.stack([(p[:, 0] - R["front"]) / R["H"], (R["ankle"] - p[:, 1]) / R["H"]], 1)


HIP_MAX = 0.10      # 공격자 골반이 마네킹 앞쪽 선보다 이만큼(마네킹 키 기준) 더 들어간 프레임은 골격이 마네킹으로 넘어간 것으로 봄
JUMP_MAX = 0.30     # 공격자 골반이 한 프레임(30fps)에 이만큼 넘게 튄 프레임도 추적 실패로 봄
FILTER_TRACKING = True


def valid_frames(A, R):
    """추적 실패로 보이는 프레임을 뺀 프레임 목록"""
    fs = sorted(A); ok = []; prev = None
    for f in fs:
        h = _to_ruler(A[f], R)[[23, 24]].mean(0)
        jump = 0.0 if prev is None else float(np.linalg.norm(h - prev))
        prev = h
        if h[0] > HIP_MAX or jump > JUMP_MAX:
            continue
        ok.append(f)
    return ok if len(ok) >= 3 else fs


def contact_frame(A, R):
    """공격자 팔다리 끝(손목·발목) 중 하나가 마네킹 쪽으로 가장 깊이 들어간 프레임 (닿는 순간으로 봄).
    ('처음 마네킹 앞쪽 선을 넘는 프레임'도 시험했지만, 공격 전 가드 자세에서 이미 넘는 경우가 많아 더 나빴음: 31%/34%)"""
    best = None
    for f in (valid_frames(A, R) if FILTER_TRACKING else sorted(A)):
        d = _to_ruler(A[f], R)[[15, 16, 27, 28], 0].max()
        if best is None or d > best[0]:
            best = (d, f)
    return best[1]


def contact_features_v2(path):
    A, M = load_2d(path); R = ruler(M)
    if R is None or len(A) < 5:
        return None, None
    f0 = contact_frame(A, R)
    near = sorted(A, key=lambda f: abs(f - f0))[:TOPK]     # 닿는 순간 주변 몇 프레임 평균
    Q = np.mean([_to_ruler(A[f], R) for f in near], 0)
    feat = np.concatenate([Q[JOINTS][:, ::-1].reshape(-1),  # (높이, 깊이) x 8
                           [Q[[23, 24], 1].mean(), Q[0, 1]]]).astype(np.float32)
    return feat, dict(contact_frame=f0)


def contact_window(path, offsets=(0,), half=7):
    """닿는 순간을 가운데 둔 15프레임(0.5초) 동안 공격자 관절 12개의 마네킹 기준 좌표"""
    A, M = load_2d(path); R = ruler(M)
    if R is None or len(A) < 5:
        return []
    f0 = contact_frame(A, R); fs = sorted(A)
    out = []
    for o in offsets:
        rows = []
        for t in range(f0 + o - half, f0 + o + half + 1):
            g = min(fs, key=lambda f: abs(f - t))           # 그 시각에 가장 가까운 프레임 (빈 프레임 대신)
            rows.append(_to_ruler(A[g], R)[WINDOW_JOINTS].reshape(-1))
        out.append(np.array(rows, np.float32))
    return out
