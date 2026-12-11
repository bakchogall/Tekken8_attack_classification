# p1_2_post_processing.py
# p1이 만든 관절 좌표(.npz)를 후처리해 data/processed/ 에 저장한다 (동작별 폴더 구조 유지).
#   _raw.npy    : 원본
#   _target.npy : 제공된 높이 보정 (발을 바닥 y=0에 붙임) + Unity용 CSV
#   _jump.npy   : 나만의 후처리 (점프 보정 + 다리 복원) + Unity용 CSV
#
# [나만의 후처리 1] 점프 보정
#   문제: 3D 좌표는 골반이 항상 0이라 점프와 앉기를 구분할 수 없고,
#         제공된 방법은 둘 다 발을 바닥에 붙여 점프가 앉기로 바뀐다.
#   방법: 화면 속 골반(2D) 위치로 발이 바닥에서 뜬 높이를 추정하고,
#         JUMP_THRESHOLD 이상 뜬 프레임만 몸 전체를 그만큼 들어 올린다.
#
# [나만의 후처리 2] 다리 복원
#   문제: MediaPipe가 다리가 겹칠 때 한두 프레임만 좌우 다리를 뒤바꿔 인식해 발이 튄다.
#   방법: 앞뒤 프레임의 중앙값에서 크게 벗어난 프레임만 앞뒤 정상 프레임 사이로 보간해 다시 채운다.
#         (뼈 길이 유지, 정상 프레임은 그대로)
#
# 사용: 아래 사용자 설정의 PICK(비교할 영상 번호), VIEW(raw/target/jump), FRAME 을 바꿔 실행.
#       후처리 방법을 바꾼 뒤에는 REPROCESS = True 로 한 번 실행.


import os
import sys
from glob import glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_project 폴더
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)          # utils 폴더를 찾을 수 있게 등록

SOURCE_DIRS = [
    os.path.join(ROOT, "data", "raw_keypoints"),
    os.path.join(ROOT, "data", "test_keypoints"),
]
OUT_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

# ===================== 사용자 설정 =====================
# False: 이미 처리한 파일은 건너뜀 / True: 전부 다시 처리 (후처리 방법을 바꿨을 때)
REPROCESS = False

# [추가 후처리] 점프 보정
JUMP = True
JUMP_THRESHOLD = 0.10     # 발이 바닥에서 이 높이(m) 이상 떴다고 추정되면 점프로 판단
JUMP_WINDOW_SEC = 2.0     # 서 있을 때의 화면 속 골반 위치를 구하는 구간 길이 (초)

# [추가 후처리 2] 다리 복원 (튄 프레임 보정)
LEG_REPAIR = True
REPAIR_SPIKE_DEV = 0.20   # 무릎/발목이 앞뒤 프레임의 중앙값에서 이만큼(m) 이상 벗어나면 '튄 프레임'
REPAIR_SPIKE_WINDOW = 7   # 중앙값을 구하는 프레임 수 (홀수). 이 길이의 절반보다 짧게 튄 것만 잡는다
REPAIR_MAX_GAP = 5        # 튄 프레임이 이 개수보다 길게 이어지면 실제 동작으로 보고 복원하지 않음

# 비교할 파일 번호 (실행하면 번호 목록이 출력됨)
PICK = 3

# 전/후 비교 그래프 저장 (pip install matplotlib 필요)
COMPARE = True

# 모든 영상의 정확한 수치를 표로 저장 (data/processed/summary.md)
SUMMARY = True

# Viser로 3D 동작 보기 (viser 설치 + utils/viser_test.py 필요)
VISUALIZE = True
VIEW = "raw"        # "raw" = 후처리 전,  "target" = 후처리 후,  "jump" = 점프 보정
# 특정 프레임 하나만 멈춰서 보기 (예: FRAME = 803). None 이면 지금처럼 전체 재생
FRAME = None
# ======================================================

LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_FOOT, RIGHT_FOOT = 31, 32


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values.astype(np.float32)  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """
    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 프레임마다 두 발 중 더 낮은 쪽의 y값 → 그 프레임의 바닥 높이
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 바닥=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def load_image_points(npz_path):
    """p1이 저장한 화면 속 관절 위치 (T,33,2) 픽셀 단위. 예전 npz 라 없으면 None"""
    d = np.load(npz_path, allow_pickle=True)
    if "image" not in d:
        return None
    data = d["data"].astype(float)
    order = np.lexsort((data[:, 1], data[:, 0]))                      # load_raw_keypoints 와 같은 순서
    width, height = d["image_size"]
    T = len(np.unique(data[:, 0]))
    return d["image"][order].reshape(T, 33, 2) * np.array([width, height], dtype=np.float32)


# (자식 관절, 부모 관절): 엉덩이 → 무릎 → 발목 → 뒤꿈치/발끝
LEG_CHAINS = [[(25, 23), (27, 25), (29, 27), (31, 27)],      # 왼쪽 다리
              [(26, 24), (28, 26), (30, 28), (32, 28)]]      # 오른쪽 다리


def repair_spiked_legs(seq):
    """
    [나만의 후처리 2] 다리 복원: 한두 프레임만 튄(좌우 다리가 뒤바뀐) 무릎/발목 프레임을 앞뒤 정상 프레임으로 다시 채운다
    seq: (T,33,3) → 복원된 (T,33,3)
    """
    out = seq.copy()
    T = len(seq)
    idx = np.arange(T)
    half = REPAIR_SPIKE_WINDOW // 2

    for (knee, ankle), chain in zip(((25, 27), (26, 28)), LEG_CHAINS):
        # 1) 무릎/발목이 앞뒤 프레임의 중앙값에서 크게 벗어난 프레임 (+ 앞뒤 1프레임)
        spike = np.zeros(T, dtype=bool)
        for j in (knee, ankle):
            pts = np.pad(seq[:, j], ((half, half), (0, 0)), mode="edge")
            med = np.median(np.lib.stride_tricks.sliding_window_view(pts, REPAIR_SPIKE_WINDOW, axis=0), axis=-1)
            spike |= np.linalg.norm(seq[:, j] - med, axis=1) > REPAIR_SPIKE_DEV
        spike = np.convolve(spike.astype(int), np.ones(3, int), mode="same") > 0

        # 2) 너무 길게 이어지거나 맨 앞/뒤에 있는 것은 복원하지 않음 (실제 동작을 지우지 않기 위해)
        fix = np.zeros(T, dtype=bool)
        i = 0
        while i < T:
            if spike[i]:
                j = i
                while j + 1 < T and spike[j + 1]:
                    j += 1
                if (j - i + 1) <= REPAIR_MAX_GAP and i > 0 and j < T - 1:
                    fix[i:j + 1] = True
                i = j + 1
            else:
                i += 1
        if not fix.any():
            continue

        # 3) 엉덩이 → 무릎 → 발목 → 발 순서로, 부모 기준 상대 위치를 보간하고 뼈 길이는 원래 길이(중앙값)로 유지
        for child, parent in chain:
            rel = seq[:, child] - seq[:, parent]
            length = np.median(np.linalg.norm(rel[~fix], axis=1))
            rel_new = np.stack([np.interp(idx, idx[~fix], rel[~fix, k]) for k in range(3)], axis=1)
            rel_new /= np.maximum(np.linalg.norm(rel_new, axis=1, keepdims=True), 1e-6)
            rel_new *= length
            out[fix, child] = out[fix, parent] + rel_new[fix]
    return out


def create_jump_corrected_target(raw_seq, image_pts, fps):
    """
    [나만의 후처리] 점프 보정
    1) 제공된 높이 보정을 그대로 적용한다 (발을 바닥에 붙임)
    2) 화면 속 골반 위치로 "몸이 실제로 위로 떴는지"를 본다
       - 미터/픽셀 비율 = 3D 상체 길이(어깨~골반) ÷ 화면 속 상체 길이
       - 서 있을 때의 화면 속 골반 위치 = 앞뒤 JUMP_WINDOW_SEC 초 동안의 중앙값
       - 골반이 위로 올라간 거리 = (서 있을 때 위치 − 지금 위치) × 미터/픽셀
    3) 발이 바닥에서 뜬 높이 = 서 있을 때 골반 높이 + 골반이 올라간 거리 − 지금 골반~발 거리
       앉으면 골반이 내려간 만큼 다리도 접혀서 ≈ 0, 점프하면 양수가 된다
    4) 뜬 높이가 JUMP_THRESHOLD 이상인 프레임만 몸 전체를 그만큼 들어 올린다
    (앞 단계로 LEG_REPAIR 가 켜져 있으면 튄 다리 프레임을 먼저 복원한다)
    반환: (보정된 동작, 점프로 판단된 프레임 표시 (T,))
    """
    if LEG_REPAIR:
        raw_seq = repair_spiked_legs(raw_seq)       # 튄 다리 프레임 복원 (원본 raw 는 그대로 저장됨)
    target = create_height_corrected_target(raw_seq)
    if image_pts is None:
        return target, np.zeros(len(raw_seq), dtype=bool)

    hip_to_foot = -np.minimum(raw_seq[:, LEFT_FOOT, 1], raw_seq[:, RIGHT_FOOT, 1])   # 지금 골반~발 거리
    shoulder_3d = (raw_seq[:, 11] + raw_seq[:, 12]) / 2
    hip_3d = (raw_seq[:, LEFT_HIP] + raw_seq[:, RIGHT_HIP]) / 2
    shoulder_2d = (image_pts[:, 11] + image_pts[:, 12]) / 2
    hip_2d = (image_pts[:, LEFT_HIP] + image_pts[:, RIGHT_HIP]) / 2
    m_per_px = np.median(np.linalg.norm(shoulder_3d - hip_3d, axis=1) /
                         np.maximum(np.linalg.norm(shoulder_2d - hip_2d, axis=1), 1e-6))

    window = int((fps or 30) * JUMP_WINDOW_SEC) | 1
    hip_px = pd.Series(hip_2d[:, 1])
    standing_px = hip_px.rolling(window, center=True, min_periods=1).median().to_numpy()
    hip_up = (standing_px - hip_2d[:, 1]) * m_per_px                # 화면 위쪽이 +

    standing_height = np.median(hip_to_foot)                        # 서 있을 때 골반 높이
    lift = standing_height + hip_up - hip_to_foot                   # 발이 바닥에서 뜬 높이 (추정)
    jump = lift >= JUMP_THRESHOLD

    out = target.copy()
    out[jump, :, 1] += lift[jump, None]
    return out, jump


def jump_segments(jump, frames, fps, min_len=3):
    """점프로 판단된 구간을 영상 시간으로"""
    segs, start = [], None
    for i, v in enumerate(np.append(jump, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                segs.append((start, i - 1))
            start = None
    if not segs:
        return "없음"
    def t(f):
        return time_text(f, frames, fps).replace("영상 ", "")
    return ", ".join(f"{a}~{b} ({t(a)}~{t(b)})" for a, b in segs)


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """
    T, n_landmarks, _ = motion.shape
    rows = []
    for t in range(T):
        for landmark in range(n_landmarks):
            x, y, z = motion[t, landmark]
            rows.append([t, landmark, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"    Unity CSV: {output_path}  ({T} frames)")


def print_stats(label, seq):
    """발/골반 높이의 범위를 숫자로 요약 (보고서용)"""
    foot = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    pelvis = (seq[:, LEFT_HIP, 1] + seq[:, RIGHT_HIP, 1]) / 2
    print(f"    [{label}] 발 높이: 최소 {foot.min():+.3f} / 최대 {foot.max():+.3f} / 평균 {foot.mean():+.3f} m"
          f"   골반 높이 평균: {pelvis.mean():+.3f} m")


_fps_cache = {}


def video_info(target_path):
    """target.npy 경로 → (원래 영상 프레임 번호 배열, fps 또는 None)"""
    rel = os.path.relpath(target_path, OUT_DIR)                   # raw_keypoints\동작\영상_target.npy
    source = rel.split(os.sep)[0]
    base = rel[len(source) + 1:].replace("_target.npy", "")      # 동작\영상
    npz_path = os.path.join(ROOT, "data", source, base + ".npz")
    frames = np.unique(np.load(npz_path, allow_pickle=True)["data"][:, 0].astype(int))

    video_dir = "raw_videos" if source == "raw_keypoints" else "test_videos"
    candidates = glob(os.path.join(ROOT, "data", video_dir, glob_escape(base) + ".*"))
    fps = None
    if candidates:
        path = candidates[0]
        if path not in _fps_cache:
            _fps_cache[path] = read_fps(path)
        fps = _fps_cache[path]
    return frames, fps


def glob_escape(text):
    return text.replace("[", "[[]")


def read_fps(path):
    """영상의 초당 프레임 수 (경로에 한글이 있어 못 열면 임시 폴더에 복사해서 다시 시도)"""
    try:
        import cv2, shutil, tempfile
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            tmp = os.path.join(tempfile.gettempdir(), "p1_2_tmp" + os.path.splitext(path)[1])
            shutil.copyfile(path, tmp)
            cap = cv2.VideoCapture(tmp)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps if fps and fps > 0 else None
    except Exception:
        return None


def time_text(frame_idx, frames, fps):
    """감지 프레임 번호 → '영상 0:26.83' (fps를 모르면 원래 프레임 번호만)"""
    original = int(frames[frame_idx])
    if not fps:
        return f"영상 {original}번째 프레임"
    sec = original / fps
    return f"영상 {int(sec // 60)}:{sec % 60:05.2f}"


def spike_frames(raw, top=3, min_gap=15):
    """발 높이가 앞 프레임보다 가장 크게 변한 프레임 (튐) 상위 top개: [(프레임, 변화량)]"""
    foot = np.minimum(raw[:, LEFT_FOOT, 1], raw[:, RIGHT_FOOT, 1])
    jump = np.abs(np.diff(foot))                     # jump[i] = 프레임 i → i+1 변화량
    picked = []
    for i in np.argsort(jump)[::-1]:
        if all(abs(i + 1 - f) >= min_gap for f, _ in picked):
            picked.append((int(i + 1), float(jump[i])))
        if len(picked) == top:
            break
    return sorted(picked)


def write_summary(saved_targets):
    """모든 영상의 정확한 수치를 data/processed/summary.md 표로 저장"""
    lines = ["# 후처리 전/후 수치 요약", "",
             "프레임 번호는 사람이 감지된 프레임 기준 (그래프 가로축과 같음)",
             "영상 시간은 원래 영상에서의 위치 (분:초) → 영상 플레이어에서 그 시점을 찾아 확인", "",
             "| 번호 | 동작 | 영상 | 프레임 수 | 보정 전 발 높이 평균 | 보정 전 발 높이 범위 | "
             "보정 전 골반 평균 | 보정 후 골반 평균 | 보정 후 골반 최저 (프레임, 영상 시간) | 발 좌표가 크게 튄 프레임 (변화량, 영상 시간) | fps | "
             "점프로 판단된 구간 (프레임, 영상 시간) | 점프 구간 골반 최저: 제공된 보정 → 점프 보정 | 점프 구간 발이 뜬 최대 높이 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(saved_targets):
        raw = np.load(t.replace("_target.npy", "_raw.npy"))
        target = np.load(t)
        rel = os.path.relpath(t, OUT_DIR).split(os.sep)
        cls = rel[1] if len(rel) > 2 else "-"
        video = os.path.basename(t).replace("_target.npy", "").replace("|", "/")
        foot = np.minimum(raw[:, LEFT_FOOT, 1], raw[:, RIGHT_FOOT, 1])
        pr = (raw[:, LEFT_HIP, 1] + raw[:, RIGHT_HIP, 1]) / 2
        pt = (target[:, LEFT_HIP, 1] + target[:, RIGHT_HIP, 1]) / 2
        frames, fps = video_info(t)
        spikes = ", ".join(f"{f} ({d:.2f} m, {time_text(f, frames, fps)})" for f, d in spike_frames(raw))
        low = int(pt.argmin())
        fps_text = f"{fps:.2f}" if fps else "알 수 없음"
        lines.append(
            f"| {i} | {cls} | {video} | {len(raw)} | {foot.mean():+.3f} m | {foot.min():+.3f} ~ {foot.max():+.3f} m | "
            f"{pr.mean():+.3f} m | {pt.mean():+.3f} m | {pt.min():+.3f} m ({low}, {time_text(low, frames, fps)}) | {spikes} | {fps_text} | "
            f"{jump_cols(t, pt, frames, fps)} |")
    path = os.path.join(OUT_DIR, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n수치 요약 저장: {path}")


def jump_cols(target_path, pt, frames, fps):
    """summary.md 의 점프 보정 비교 칸"""
    rel = os.path.relpath(target_path, OUT_DIR)
    source = rel.split(os.sep)[0]
    npz_path = os.path.join(ROOT, "data", source, rel[len(source) + 1:].replace("_target.npy", ".npz"))
    image_pts = load_image_points(npz_path)
    if image_pts is None:
        return "화면 위치 정보 없음 (p1 다시 추출 필요) | - | -"
    raw = np.load(target_path.replace("_target.npy", "_raw.npy"))
    jump_seq, jump_mask = create_jump_corrected_target(raw, image_pts, fps)
    if not jump_mask.any():
        return "없음 | - | -"
    pj = (jump_seq[:, LEFT_HIP, 1] + jump_seq[:, RIGHT_HIP, 1]) / 2
    lift = np.minimum(jump_seq[:, LEFT_FOOT, 1], jump_seq[:, RIGHT_FOOT, 1])
    return (f"{jump_segments(jump_mask, frames, fps)} | "
            f"{pt[jump_mask].min():+.3f} m → {pj[jump_mask].min():+.3f} m | {lift[jump_mask].max():.3f} m")


def plot_compare(raw, target, out_png, jump=None):
    """후처리 전/후의 발 높이와 골반 높이를 프레임별 그래프로 저장"""
    import matplotlib
    matplotlib.use("Agg")                     # 창을 띄우지 않고 파일로만 저장
    import matplotlib.pyplot as plt

    frames = np.arange(len(raw))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    series = [(raw, "Before (raw)", "-"), (target, "After (height corrected)", "-")]
    if jump is not None:
        series.append((jump, "After (ours: jump-aware)", "-"))
    for seq, name, style in series:
        foot = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
        pelvis = (seq[:, LEFT_HIP, 1] + seq[:, RIGHT_HIP, 1]) / 2
        axes[0].plot(frames, foot, style, label=name, linewidth=1)
        axes[1].plot(frames, pelvis, style, label=name, linewidth=1)
    for ax, title in zip(axes, ["Lowest foot height (y)", "Pelvis height (y)"]):
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")   # 바닥(0) 기준선
        ax.set(title=title, xlabel="Frame", ylabel="Height (m)")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"    비교 그래프 저장: {out_png}")


def short(name, n=40):
    return name if len(name) <= n else name[:n] + "…"


def choose_file(saved_targets):
    """파일 목록을 동작별로 보기 좋게 출력하고, 전체 목록은 텍스트 파일로 저장. 고른 번호를 돌려줌."""
    rows = []
    for i, t in enumerate(saved_targets):
        rel = os.path.relpath(t, OUT_DIR)                        # raw_keypoints\BAD\영상_target.npy
        parts = rel.split(os.sep)
        source, cls = parts[0], parts[1] if len(parts) > 2 else "-"
        video = os.path.basename(rel).replace("_target.npy", "")
        rows.append((i, source, cls, video))

    # 전체 이름은 텍스트 파일로 (VS Code에서 열어 보기)
    list_path = os.path.join(OUT_DIR, "file_list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        f.write("번호\t구분\t동작\t영상 이름\n")
        for i, source, cls, video in rows:
            f.write(f"{i}\t{source}\t{cls}\t{video}\n")

    # 터미널에는 동작별로 짧게
    print("\n" + "=" * 60)
    print(" 파일 목록 (번호: 영상 이름)   ※ 전체 이름은 data\\processed\\file_list.txt")
    print("=" * 60)
    current = None
    for i, source, cls, video in rows:
        group = f"{cls}" if source == "raw_keypoints" else f"{cls} (테스트)"
        if group != current:
            print(f"\n[{group}]")
            current = group
        print(f"  {i:3d}: {short(video)}")
    print()

    pick = PICK
    if not 0 <= pick < len(saved_targets):
        print(f"번호 {pick}는 목록에 없습니다. (0 ~ {len(saved_targets) - 1})")
        return None
    return pick


def main():
    saved_targets = []

    for src in SOURCE_DIRS:
        # [수정] 동작별 하위 폴더까지 모두 찾기
        paths = sorted(glob(os.path.join(src, "**", "*.npz"), recursive=True))
        print(f"\n{os.path.basename(src)}: {len(paths)}개 파일")

        for path in paths:
            rel = os.path.relpath(path, src)                 # 예: forehand\video1.npz
            base = os.path.splitext(rel)[0]
            out_base = os.path.join(OUT_DIR, os.path.basename(src), base)
            os.makedirs(os.path.dirname(out_base), exist_ok=True)

            # [추가] 이미 결과가 있으면 건너뜀
            done = os.path.exists(out_base + "_target.npy") and (not JUMP or os.path.exists(out_base + "_jump.npy"))
            if not REPROCESS and done:
                saved_targets.append(out_base + "_target.npy")
                continue

            print(f"  - {rel}")

            # 1) Load raw BlazePose sequence
            raw_seq = load_raw_keypoints(path)               # (T,33,3)
            np.save(out_base + "_raw.npy", raw_seq)

            # 2) Create height-corrected target
            target_seq = create_height_corrected_target(raw_seq)
            np.save(out_base + "_target.npy", target_seq)
            saved_targets.append(out_base + "_target.npy")

            # 3) Unity용 CSV
            export_unity_csv(target_seq, out_base + "_target.csv")

            # 4) [나만의 후처리] 보이는 발만 믿는 높이 보정
            if JUMP:
                image_pts = load_image_points(path)
                fps = video_info(out_base + "_target.npy")[1]
                jump_seq, jump = create_jump_corrected_target(raw_seq, image_pts, fps)
                np.save(out_base + "_jump.npy", jump_seq)
                export_unity_csv(jump_seq, out_base + "_jump.csv")
                if image_pts is None:
                    print("    점프 보정: 화면 위치 정보 없음 → 제공된 방법 결과 사용 (p1 다시 추출 필요)")
                else:
                    print(f"    점프 보정: 점프로 판단된 프레임 {int(jump.sum())}개")
                if LEG_REPAIR:
                    n_fix = int((np.abs(jump_seq[:, :, [0, 2]] - target_seq[:, :, [0, 2]]).max(axis=(1, 2)) > 1e-6).sum())
                    print(f"    다리 복원: 튄 프레임을 다시 채운 프레임 {n_fix}개")

    print("\nDone processing all keypoint files.")

    if not saved_targets:
        return

    if SUMMARY:
        write_summary(saved_targets)

    # ---------- 처리한 파일 목록 (번호로 선택) ----------
    pick = choose_file(saved_targets)
    if pick is None:
        return
    target_path = saved_targets[pick]
    raw_path = target_path.replace("_target.npy", "_raw.npy")
    raw, target = np.load(raw_path), np.load(target_path)
    print(f"\n선택한 파일 [{pick}]: {os.path.relpath(target_path, OUT_DIR)}  ({len(raw)} frames)")
    print_stats("전(raw)", raw)
    print_stats("후(target)", target)
    jump_path = target_path.replace("_target.npy", "_jump.npy")
    jump = np.load(jump_path) if os.path.exists(jump_path) else None
    if jump is not None:
        print_stats("점프 보정(jump)", jump)

    # ---------- 전/후 비교 그래프 ----------
    if COMPARE:
        rel = os.path.relpath(target_path, OUT_DIR).replace("_target.npy", "_compare.png")
        plot_compare(raw, target, os.path.join(OUT_DIR, "plots", rel), jump)

    # ---------- Viser로 3D 동작 보기 ----------
    if VISUALIZE:
        from utils.viser_test import PoseViser
        if VIEW == "jump" and jump is None:
            print("점프 보정 결과가 없습니다. JUMP = True 로 다시 실행해 주세요.")
            return
        motion = {"raw": raw, "target": target, "jump": jump}.get(VIEW, target)
        if FRAME is not None:
            if not 0 <= FRAME < len(motion):
                print(f"FRAME({FRAME})이 범위를 벗어났습니다. (0 ~ {len(motion) - 1})")
                return
            frames, fps = video_info(target_path)
            print(f"\n{FRAME} 프레임만 멈춘 상태로 표시 ({time_text(FRAME, frames, fps)})")
            motion = np.repeat(motion[FRAME:FRAME + 1], 30, axis=0)   # 같은 자세를 반복 → 정지 화면
        print(f"\nViser 시각화: {VIEW} (브라우저에서 출력된 주소를 여세요)")
        vis = PoseViser(fps=30)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()