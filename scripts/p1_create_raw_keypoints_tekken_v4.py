# p1_create_raw_keypoints_tekken_v4.py
# 철권 영상에서 "공격 캐릭터"의 3D 관절 좌표(33개)를 뽑아 .npz 로 저장한다.
#
#   data/raw_videos/<클래스>/*.mp4   →  data/raw_keypoints_mediapipe/<클래스>/*.npz   (비교 실험용)
#   data/test_videos/<클래스>/*.mp4  →  data/test_keypoints/<클래스>/*.npz  (테스트용)
#   저장 형식은 p1_create_raw_keypoints.py 와 같다 (data, image, image_size) → p2 를 그대로 쓸 수 있음.
#   추가로 chosen(프레임별로 고른 사람: 0/1 = 두 명 인식에서 고름, -1 = 다시 찾기로 복원)과
#   fps(영상의 초당 프레임 수, 영상마다 다를 수 있어서 특징 계산 때 30fps로 맞추는 데 씀),
#   mannequin(마네킹 화면 좌표: 프레임 번호 + 관절 33개의 x, y, visibility. 공격 높이를 재는 '자'로만 씀)를 저장한다.
#
# 기존 방식(한 명 인식)의 문제와 이 파일에서 바꾼 것:
#   1) 한 명만 추적해서 마네킹으로 넘어감        → 두 명을 동시에 인식 (MediaPipe Tasks PoseLandmarker, num_poses=2)
#   2) 위치만으로 고르면 점프·카메라 이동 때 뒤바뀜 → 위치 + 겉모습(옷 색 히스토그램)으로 공격 캐릭터/마네킹 구분
#   3) 화면 밖으로 날아간 마네킹 조각을 사람으로 봄 → 관절 대부분이 화면 밖인 골격은 후보에서 제외
#   4) 같은 사람에게 골격이 두 개 겹쳐 잡힘       → 골반 위치가 거의 같은 골격은 하나만 사용
#   5) 공격 순간에 공격 캐릭터를 아예 못 찾음      → 직전 위치 주변을 잘라 확대해서 다시 찾기
#   위쪽 22%(HUD) 자르기, 검은 프레임 건너뛰기는 기존과 같다.
#   가정: 영상이 시작할 때 공격 캐릭터는 화면 왼쪽(1P), 마네킹은 오른쪽에 있다.
#
# 필요한 것: models/pose_landmarker_heavy.task
# 이미 .npz 가 있는 영상은 건너뛴다 (다시 처리하려면 그 .npz 를 지우면 됨).

import os
import shutil
import tempfile
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_project 폴더
TRAIN_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints_mediapipe")   # 최종 모델은 YOLO 결과(data/raw_keypoints)를 쓴다. 이 폴더는 비교 실험(E0~T1)용
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints_mediapipe")
MODEL_PATH = os.path.join(ROOT, "models", "pose_landmarker_heavy.task")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")

# ---------------- 설정 ----------------
CROP_TOP = 0.22          # 위쪽 이 비율만큼 잘라냄 (HUD 제거)
BLACK_FRAME_MEAN = 8     # 평균 밝기가 이보다 어두우면 검은 프레임으로 보고 건너뜀
MIN_INSIDE = 0.6         # 관절 중 화면 안에 있는 비율이 이보다 작으면 후보에서 제외
DUP_DIST = 0.04          # 골반 중심이 이 거리(화면 비율)보다 가까운 두 골격은 같은 사람으로 봄
POS_W = 0.5              # 짝지을 때 위치 거리의 가중치 (겉모습 거리 0~1 에 더함)
SEP = 0.2                # 두 사람이 이 거리보다 떨어져 있을 때만 겉모습 기억을 갱신
EMA = 0.1                # 겉모습 기억 갱신 속도
REDETECT_MAXGAP = 15     # 공격 캐릭터를 마지막으로 찾은 뒤 이 프레임 수 안에서만 다시 찾기
REDETECT_SCALE = 1.8     # 다시 찾을 때 직전 골격 사각형을 이만큼 키워서 자름
REDETECT_MAXMOVE = 0.25  # 다시 찾은 골반이 직전 위치에서 이보다 멀면 버림

CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


def open_video(video_path):
    """영상 열기. 경로의 한글 때문에 실패하면 임시 폴더(영문 경로)에 복사해서 다시 연다."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        return cap, None
    tmp_path = os.path.join(tempfile.gettempdir(), "p1_v4_tmp_video" + os.path.splitext(video_path)[1])
    shutil.copyfile(video_path, tmp_path)
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    return cap, tmp_path


def load_model_bytes():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"모델 파일이 없습니다: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:      # 경로에 한글이 있어도 되도록 바이트로 읽음
        return f.read()


def make_video_landmarker(buf):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=buf),
        running_mode=vision.RunningMode.VIDEO, num_poses=2,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))


def make_image_landmarker(buf):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=buf),
        running_mode=vision.RunningMode.IMAGE, num_poses=2,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3))


def to_arrays(norm, world):
    p = np.array([[l.x, l.y, l.visibility] for l in norm], np.float32)
    w = np.array([[l.x, -l.y, l.z, l.visibility] for l in world], np.float32)   # y 뒤집기 (위쪽이 +)
    return p, w


def hipc(p):
    return p[[23, 24], :2].mean(0)


def inside(p):
    return float(((p[:, 0] >= 0) & (p[:, 0] <= 1) & (p[:, 1] >= 0) & (p[:, 1] <= 1)).mean())


def hist_of(hsv, p, w, h):
    """팔다리·몸통 부분의 색 분포 (공격 캐릭터와 마네킹을 겉모습으로 구분하기 위함)"""
    xy = np.clip((p[11:33, :2] * [w, h]).astype(np.int32), [0, 0], [w - 1, h - 1])
    m = np.zeros((h, w), np.uint8)
    for a, b in CONN:
        cv2.line(m, tuple(int(v) for v in xy[a - 11]), tuple(int(v) for v in xy[b - 11]), 255, max(6, w // 60))
    cv2.fillConvexPoly(m, cv2.convexHull(xy[[0, 1, 13, 12]]), 255)
    hst = cv2.calcHist([hsv], [0, 1, 2], m, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    s = hst.sum()
    return (hst / s).astype(np.float32) if s > 0 else None


def bd(a, b):
    if a is None or b is None:
        return 0.5
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def redetect(img_lm, frame, last_p, dets):
    """직전 공격 캐릭터 위치 주변을 잘라 확대해서 다시 찾는다. 찾으면 (p, w), 못 찾으면 None"""
    h, w = frame.shape[:2]
    x0, x1 = last_p[11:, 0].min() * w, last_p[11:, 0].max() * w
    ya, yb = last_p[11:, 1].min() * h, last_p[11:, 1].max() * h
    cx, cy = (x0 + x1) / 2, (ya + yb) / 2
    s = max(x1 - x0, yb - ya) * REDETECT_SCALE / 2
    X0, X1 = int(max(0, cx - s)), int(min(w, cx + s))
    Y0, Y1 = int(max(0, cy - s)), int(min(h, cy + s))
    if X1 - X0 < 20 or Y1 - Y0 < 20:
        return None
    crop = np.ascontiguousarray(cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB))
    res = img_lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    best = None
    for q, wq in zip(res.pose_landmarks, res.pose_world_landmarks):
        p, wl = to_arrays(q, wq)
        p[:, 0] = (p[:, 0] * (X1 - X0) + X0) / w          # 잘라낸 좌표 → 원래 화면 좌표
        p[:, 1] = (p[:, 1] * (Y1 - Y0) + Y0) / h
        d = float(np.hypot(*(hipc(p) - hipc(last_p))))
        if d > REDETECT_MAXMOVE:
            continue
        if any(np.hypot(*(hipc(p) - hipc(dp))) < 0.05 for dp, _ in dets):   # 이미 잡힌 사람(마네킹)과 겹치면 버림
            continue
        if best is None or d < best[0]:
            best = (d, p, wl)
    return None if best is None else (best[1], best[2])


def extract(video_path, out_path, buf):
    cap, tmp_path = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    y0 = int(H * CROP_TOP)
    vid_lm = make_video_landmarker(buf)       # 영상마다 새로 만듦 (앞 영상의 추적 정보가 섞이지 않게)
    img_lm = make_image_landmarker(buf)

    tA = tM = None; pA = pM = None            # 겉모습 기억, 직전 골반 위치 (A=공격 캐릭터, M=마네킹)
    last_p, last_f = None, None
    rows, img_rows, chosen = [], [], []
    m_rows = []                               # 마네킹 화면 좌표 (높이를 재는 기준으로만 사용)
    fi = 0; n_redet = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = frame[y0:]
        if frame.mean() < BLACK_FRAME_MEAN:   # 검은 프레임: 건너뛰고 처음 상태로 (프레임 번호는 유지)
            tA = tM = pA = pM = None; last_p = None
            fi += 1
            continue
        h, w = frame.shape[:2]
        res = vid_lm.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))),
            int(fi * 1000.0 / fps))
        dets = [to_arrays(q, wq) for q, wq in zip(res.pose_landmarks, res.pose_world_landmarks)]
        valid = []
        for k, (p, _) in enumerate(dets):
            if inside(p) < MIN_INSIDE:
                continue
            if any(np.hypot(*(hipc(p) - hipc(dets[q][0]))) < DUP_DIST for q in valid):
                continue
            valid.append(k)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        Hs = {k: hist_of(hsv, dets[k][0], w, h) for k in valid}
        a = None; m = None
        if tA is None:
            if len(valid) >= 2:               # 두 명이 보이는 첫 프레임: 왼쪽 = 공격 캐릭터
                o = sorted(valid, key=lambda k: hipc(dets[k][0])[0])
                a, m = o[0], o[-1]
                tA, tM = Hs[a], Hs[m]; pA, pM = hipc(dets[a][0]), hipc(dets[m][0])
            elif len(valid) == 1 and hipc(dets[valid[0]][0])[0] < 0.5:
                a = valid[0]
        else:
            def cost(k, who):
                t, pp = (tA, pA) if who == "A" else (tM, pM)
                return bd(Hs[k], t) + POS_W * float(np.hypot(*(hipc(dets[k][0]) - pp)))
            if len(valid) >= 2:
                best = None
                for i in valid:
                    for j in valid:
                        if i != j:
                            s = cost(i, "A") + cost(j, "M")
                            if best is None or s < best[0]:
                                best = (s, i, j)
                _, a, m = best
                if np.hypot(*(hipc(dets[a][0]) - hipc(dets[m][0]))) > SEP:
                    if Hs[a] is not None and Hs[m] is not None:
                        tA = (1 - EMA) * tA + EMA * Hs[a]; tM = (1 - EMA) * tM + EMA * Hs[m]
                pA, pM = hipc(dets[a][0]), hipc(dets[m][0])
            elif len(valid) == 1:
                k = valid[0]
                if cost(k, "A") < cost(k, "M"):
                    a = k; pA = hipc(dets[k][0])
                else:
                    m = k; pM = hipc(dets[k][0])

        if m is not None and tA is not None:
            mp_ = dets[m][0]
            m_rows.append([fi] + mp_[:, :3].reshape(-1).tolist())   # 프레임, (x, y, visibility) x 33
        pick = None
        if a is not None:
            pick = dets[a]; chosen.append([fi, a])
        elif last_p is not None and fi - last_f <= REDETECT_MAXGAP:
            r = redetect(img_lm, frame, last_p, [dets[k] for k in valid])
            if r is not None:
                pick = r; chosen.append([fi, -1]); n_redet += 1
        if pick is not None:
            p, wl = pick
            last_p, last_f = p, fi
            for i in range(33):
                rows.append([fi, i, wl[i, 0], wl[i, 1], wl[i, 2], wl[i, 3]])
            img_rows.extend(p[:, :2].tolist())
        fi += 1

    vid_lm.close(); img_lm.close(); cap.release()
    if tmp_path and os.path.exists(tmp_path):
        os.remove(tmp_path)
    if not rows:
        print("  ⚠ 공격 캐릭터를 찾지 못해 저장하지 않았습니다.")
        return
    np.savez(out_path, data=np.array(rows, dtype=np.float64),
             image=np.asarray(img_rows, dtype=np.float32),
             image_size=np.array([W, H - y0], dtype=np.int32),
             chosen=np.asarray(chosen, dtype=np.int32),
             fps=np.float32(fps),
             mannequin=np.asarray(m_rows, dtype=np.float32).reshape(-1, 1 + 33 * 3))
    n_saved = len(chosen)
    print(f"  📌 저장: {os.path.basename(out_path)}  (전체 {fi}프레임 중 {n_saved}프레임, 그중 다시 찾기로 복원 {n_redet})")


def process_folder(video_root, keypoint_root, title, buf):
    if not os.path.isdir(video_root):
        print(f"\n===== {title}: 폴더 없음 ({video_root}) =====")
        return
    class_dirs = sorted(d for d in os.listdir(video_root) if os.path.isdir(os.path.join(video_root, d)))
    print(f"\n===== {title}: 클래스 폴더 {len(class_dirs)}개 {class_dirs} =====")
    for cls in class_dirs:
        in_dir = os.path.join(video_root, cls)
        out_dir = os.path.join(keypoint_root, cls)
        os.makedirs(out_dir, exist_ok=True)
        videos = sorted(f for f in os.listdir(in_dir) if f.lower().endswith(VIDEO_EXTS))
        print(f"\n[{cls}] 영상 {len(videos)}개")
        for f in videos:
            name = os.path.splitext(f)[0]
            out_path = os.path.join(out_dir, f"{name}.npz")
            if os.path.exists(out_path):
                print(f"  - 이미 처리됨, 건너뜀: {f}")
                continue
            print(f"  - 처리 중: {f}")
            extract(os.path.join(in_dir, f), out_path, buf)


def main():
    buf = load_model_bytes()
    process_folder(TRAIN_VIDEO_DIR, RAW_KEYPOINT_DIR, "학습용 영상", buf)
    process_folder(TEST_VIDEO_DIR, RAW_TEST_DIR, "테스트용 영상", buf)
    print("\n완료!")


if __name__ == "__main__":
    main()
